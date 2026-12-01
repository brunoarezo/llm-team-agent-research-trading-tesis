//+------------------------------------------------------------------+
//| OVER_gdaxi_2h_6dda4c99.mq5                                       |
//| Prima de sobrenoche del DAX: compra el cierre de la sesion       |
//| europea cuando el rango del dia fue estrecho y el cierre quedo   |
//| arriba, y suelta en la reapertura o por stop.                    |
//|                                                                  |
//| LAS HORAS SON FIJAS, NO PARAMETROS                               |
//|   `CLOSE_HOUR = 16` y `OPEN_HOUR = 8` estan fuera del            |
//|   PARAM_SPACE a proposito: son el cierre y la reapertura del     |
//|   contado europeo, no algo que se optimice.                      |
//|                                                                  |
//| EL RANGO ES DE SESION Y SE ACUMULA DENTRO DEL DIA                |
//|   Maximo y minimo se reinician cada dia y solo cuentan barras    |
//|   entre las 8 y las 16. Usar el maximo del dia entero seria      |
//|   mirar al futuro; usar una ventana movil daria otra cosa.       |
//|                                                                  |
//| EL ATR SE CALCULA SOBRE BARRAS DE CIERRE, NO SOBRE BARRAS        |
//|   `tr_close.shift(1).rolling(atr_n)`: la media de los rangos     |
//|   verdaderos de las quince SESIONES anteriores, con la actual    |
//|   excluida. Entre dos barras de cierre hay un dia entero, asi    |
//|   que la ventana abarca tres semanas de reloj, no quince barras. |
//|                                                                  |
//|   Y su rango verdadero compara contra el cierre de la sesion     |
//|   ANTERIOR, no contra la barra anterior.                         |
//|                                                                  |
//| EL STOP SE ARRASTRA HASTA LA SIGUIENTE ENTRADA                   |
//|   `stop_raw.where(entries).ffill()`: se fija en la barra de      |
//|   entrada y sigue vigente aunque la posicion se haya cerrado.    |
//|   No es un stop "de la posicion" sino del ultimo nivel marcado.  |
//|                                                                  |
//| LA BARRA DE ENTRADA NUNCA DISPARA SU PROPIO STOP: el fuente      |
//| escribe `& (~entries)`.                                          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN        = 15;                  // atr_n (SESIONES)
input double   InpUmbralRango = 0.8366990790481034;  // umbral_rango
input double   InpDecilMin    = 0.13560168404273484; // decil_min
input double   InpStopAtr     = 1.4671356334573753;  // stop_atr
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

#define CIERRE_EU   16
#define APERTURA_EU  8

CTesisArnes arnes;

//--- Sesion en curso.
datetime g_dia = 0;
double   g_hi = 0.0, g_lo = 0.0;
bool     g_hay_sesion = false;

//--- Historia de rangos verdaderos de las ultimas sesiones cerradas.
double g_tr[];
int    g_ntr = 0;
double g_cierre_sesion_prev = 0.0;
bool   g_hay_prev = false;

//--- Stop vigente, arrastrado desde la ultima entrada.
double g_stop = 0.0;
bool   g_hay_stop = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Empuja un rango verdadero de sesion, guardando solo los ultimos atr_n.
void EmpujarTr(const double v)
  {
   if(g_ntr < InpAtrN)
     {
      ArrayResize(g_tr, g_ntr + 1);
      g_tr[g_ntr] = v; g_ntr++;
      return;
     }
   for(int k = 1; k < g_ntr; k++)
      g_tr[k - 1] = g_tr[k];
   g_tr[g_ntr - 1] = v;
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime hora_barra = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   datetime dia = hora_barra - (hora_barra % 86400);
   if(dia != g_dia)
     { g_dia = dia; g_hay_sesion = false; }

   MqlDateTime t;
   TimeToStruct(hora_barra, t);

   //--- Acumulado de la sesion: solo entre la apertura y el cierre europeos.
   if(t.hour >= APERTURA_EU && t.hour <= CIERRE_EU)
     {
      if(!g_hay_sesion)
        { g_hi = alto; g_lo = bajo; g_hay_sesion = true; }
      else
        {
         if(alto > g_hi) g_hi = alto;
         if(bajo < g_lo) g_lo = bajo;
        }
     }

   bool entrada = false;

   if(t.hour == CIERRE_EU && g_hay_sesion)
     {
      double rango = g_hi - g_lo;
      //--- El ATR usa las sesiones ANTERIORES: se consulta antes de empujar
      //--- la de hoy, que es lo que hace el shift(1) del fuente.
      if(g_ntr >= InpAtrN && rango > 0.0)
        {
         double suma = 0.0;
         for(int k = 0; k < g_ntr; k++) suma += g_tr[k];
         double atr = suma / InpAtrN;
         if(atr > 0.0)
           {
            double posicion = (cierre - g_lo) / rango;
            if((rango / atr) < InpUmbralRango && posicion > InpDecilMin)
              {
               entrada = true;
               g_stop = g_lo - InpStopAtr * atr;
               g_hay_stop = true;
              }
           }
        }
      //--- Y ahora si se archiva la sesion que acaba de cerrar.
      double tr = rango;
      if(g_hay_prev)
         tr = MathMax(rango, MathMax(MathAbs(g_hi - g_cierre_sesion_prev),
                                     MathAbs(g_lo - g_cierre_sesion_prev)));
      EmpujarTr(tr);
      g_cierre_sesion_prev = cierre;
      g_hay_prev = true;
     }

   //--- La barra que entra NUNCA dispara su propio stop.
   bool golpe = g_hay_stop && (bajo < g_stop) && !entrada;
   bool salida = (t.hour == APERTURA_EU) || golpe;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
