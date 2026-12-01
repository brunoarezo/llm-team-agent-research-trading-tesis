//+------------------------------------------------------------------+
//| VOLA_xauusd_1h_a2dda9e2.mq5                                      |
//| Ruptura del maximo asiatico al abrir Londres, solo si el rango   |
//| asiatico fue estrecho frente al ATR; sale por trailing, a las    |
//| 16:00 o al terminar la sesion.                                   |
//|                                                                  |
//| EL DIA DE SESION EMPIEZA A LAS h_asia_ini                        |
//|   Las barras con hora >= 22 pertenecen al dia SIGUIENTE. Asia es |
//|   [22, 24) U [0, 6), Londres es [7, h_lon_fin) y el cierre       |
//|   forzado es a partir de las 16. El 6 y el 16 estan fijos en el  |
//|   fuente; el 7 tambien.                                          |
//|                                                                  |
//| EL CONTEXTO ASIATICO SE RECONSTRUYE HACIA ATRAS EN CADA BARRA    |
//|   `groupby(session_day).cummax()` + `ffill()`: en una barra de   |
//|   Londres, asia_high es el maximo de TODAS las barras asiaticas  |
//|   de su sesion y atr_ref es el ATR de la ULTIMA barra asiatica   |
//|   con ATR valido (ffill salta los NaN). El EA recorre hacia      |
//|   atras hasta que cambia la sesion. Ojo: atr_ref filtra la       |
//|   entrada, pero el trailing usa `atr[i]`, el de la barra de      |
//|   entrada, que es otro numero.                                   |
//|                                                                  |
//| UNA ENTRADA POR SESION, LAS ENTRADAS SON CRUDAS                  |
//|   `cumsum == 1`: solo la primera barra de la sesion que cumple.  |
//|   Como cada salida cae dentro de la misma sesion, nunca hay dos  |
//|   posiciones solapadas y las entradas crudas coinciden con las   |
//|   ejecutadas.                                                    |
//|                                                                  |
//| EL FIN DE SESION SE DETECTA CON LA MARCA DE TIEMPO DE LA BARRA 0 |
//|   Python cierra en la ULTIMA barra de la sesion (`exit = j - 1`  |
//|   cuando j ya es de otra sesion). En la apertura de la barra j   |
//|   su marca de tiempo ya existe (es la hora actual) y con ella se |
//|   sabe que la barra 1 fue la ultima de su sesion. No se lee      |
//|   ningun precio del indice 0. El orden de comprobacion es el del |
//|   fuente: trailing (con el maximo ya actualizado), hora >= 16,   |
//|   y por ultimo el cambio de sesion.                              |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN     = 29;                 // atr_n
input double   InpKRango   = 1.4534863892272876; // k_rango
input double   InpStopAtr  = 3.8505860189557723; // stop_atr
input int      InpHAsiaIni = 22;                 // h_asia_ini
input int      InpHLonFin  = 10;                 // h_lon_fin
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define HORA_ASIA_FIN 6    // fijo en el fuente: hours < 6
#define HORA_LON_INI  7    // fijo en el fuente: hours >= 7
#define HORA_CIERRE   16   // h_cierre, fijo en el fuente
#define MAX_BARRAS_SESION 400

CTesisArnes arnes;

bool   dentro           = false;
double max_precio       = 0.0;
double atr_entrada      = 0.0;
long   sesion_disparada = -1;   // ultima sesion con condicion cumplida

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

int HoraDe(const datetime t)
  {
   MqlDateTime s;
   TimeToStruct(t, s);
   return(s.hour);
  }

//--- Dia de sesion: el dia civil, mas uno si la hora es >= h_asia_ini.
long SesionDe(const datetime t)
  {
   long dia = (long)t / 86400;
   return(dia + ((HoraDe(t) >= InpHAsiaIni) ? 1 : 0));
  }

bool EsAsia(const int hora)
  {
   return(hora >= InpHAsiaIni || hora < HORA_ASIA_FIN);
  }

//--- Maximo, minimo y ATR de referencia de la ventana asiatica de la
//--- sesion a la que pertenece la barra `desp`, mirando solo barras
//--- anteriores a ella. Falso si no hay barras asiaticas o ninguna
//--- tiene ATR valido (los `notna` del fuente).
bool ContextoAsia(const int desp, double &alto, double &bajo, double &atr_ref)
  {
   long sesion = SesionDe(iTime(_Symbol, _Period, desp));
   bool hay_hl = false, hay_atr = false;
   for(int k = desp + 1; k < desp + MAX_BARRAS_SESION; k++)
     {
      datetime t = iTime(_Symbol, _Period, k);
      if(t == 0) break;
      if(SesionDe(t) != sesion) break;
      if(!EsAsia(HoraDe(t))) continue;
      double h = iHigh(_Symbol, _Period, k);
      double l = iLow(_Symbol,  _Period, k);
      if(!hay_hl) { alto = h; bajo = l; hay_hl = true; }
      else        { alto = MathMax(alto, h); bajo = MathMin(bajo, l); }
      //--- ffill: el ultimo ATR valido de la ventana asiatica, que
      //--- recorriendo hacia atras es el primero que aparezca.
      if(!hay_atr)
        {
         double a = 0.0;
         if(AtrSimple(k, InpAtrN, a)) { atr_ref = a; hay_atr = true; }
        }
     }
   return(hay_hl && hay_atr);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t1 = iTime(_Symbol, _Period, 1);
   double   c1 = iClose(_Symbol, _Period, 1);
   double   h1 = iHigh(_Symbol,  _Period, 1);
   if(t1 == 0 || c1 <= 0.0)
      return;

   int  hora1   = HoraDe(t1);
   long sesion1 = SesionDe(t1);
   //--- La barra que se abre: solo su marca de tiempo. Ver la cabecera.
   long sesion0 = SesionDe(arnes.BarraActual());

   double atr1 = 0.0;
   bool hay_atr1 = AtrSimple(1, InpAtrN, atr1);

   //--- Entrada: ventana de Londres, rango asiatico estrecho, ruptura.
   bool condicion = false;
   if(hora1 >= HORA_LON_INI && hora1 < InpHLonFin)
     {
      double alto = 0.0, bajo = 0.0, atr_ref = 0.0;
      if(ContextoAsia(1, alto, bajo, atr_ref))
         condicion = ((alto - bajo) < InpKRango * atr_ref) && (c1 > alto);
     }
   //--- `cumsum == 1`: solo la primera de la sesion.
   bool entrada = false;
   if(condicion && sesion1 != sesion_disparada)
     {
      entrada = true;
      sesion_disparada = sesion1;
     }

   //--- Salida, en el orden del fuente.
   bool salida = false;
   if(dentro)
     {
      if(h1 > max_precio) max_precio = h1;
      double trailing = max_precio - InpStopAtr * atr_entrada;
      if(c1 < trailing)                 salida = true;
      else if(hora1 >= HORA_CIERRE)     salida = true;
      else if(sesion0 != sesion1)       salida = true;   // ultima barra de la sesion
      if(salida) dentro = false;
     }

   if(entrada)
     {
      dentro      = true;
      max_precio  = h1;
      atr_entrada = hay_atr1 ? atr1 : 0.0;   // `if not isfinite: 0.0`
      //--- Entrada en la ultima barra de su sesion: Python la cierra ahi mismo.
      if(sesion0 != sesion1) { salida = true; dentro = false; }
     }

   //--- Conflicto: 0 barras. El motor ignoraria las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
