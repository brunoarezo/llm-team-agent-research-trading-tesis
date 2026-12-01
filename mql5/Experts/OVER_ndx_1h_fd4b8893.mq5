//+------------------------------------------------------------------+
//| OVER_ndx_1h_fd4b8893.mq5                                         |
//| Prima overnight del Nasdaq: compra en la barra que cierra la     |
//| sesion de contado (hora fija 15) si el precio esta sobre su      |
//| media de tendencia y el cierre no quedo en la parte alta de su   |
//| propia vela; suelta en la apertura (hora fija 9) o cuando el     |
//| precio cae stop_atr ATR por debajo del cierre de entrada.        |
//|                                                                  |
//| LAS HORAS DE SESION NO SON PARAMETROS                            |
//|   SESSION_CLOSE_HOUR = 15 y SESSION_OPEN_HOUR = 9 son constantes |
//|   del fuente, asi que aqui son #define y no input.               |
//|                                                                  |
//| EL ESTADO ES UN ffill DE SENALES CRUDAS, NO UNA POSICION         |
//|   raw_state pone 1 en cada senal de entrada y 0 en cada barra de |
//|   apertura, en ESE orden, y se arrastra con ffill: es el "puede  |
//|   haber posicion" del fuente, no el estado del arnes. Del mismo  |
//|   modo entry_price y entry_atr son close/atr .where(entries)     |
//|   .ffill(): se refrescan en cada SENAL de entrada, haya abierto  |
//|   el motor o no. De ahi las 4.362 salidas para 481 operaciones.  |
//|                                                                  |
//| UN ATR NaN EN LA BARRA DE ENTRADA NO BORRA EL ANTERIOR           |
//|   atr.where(entries).ffill() salta los NaN: si una senal cae con |
//|   el ATR todavia sin formar (n_tendencia 10 es menor que n_atr   |
//|   22), el ffill deja el ATR de la senal anterior. Por eso el     |
//|   port solo refresca g_entry_atr cuando el ATR es valido.        |
//|                                                                  |
//| LA POSICION EN LA VELA CON RANGO NULO VALE 0                     |
//|   ((close-low)/(high-low)).replace(inf).fillna(0.0): 0/0 es NaN  |
//|   y acaba en 0.0, que SI cumple "no euforico".                   |
//|                                                                  |
//| CALENTAMIENTO: g_estado, g_entry_price y g_entry_atr son estado  |
//|   propio y el tester no dispara OnTick sobre las ~100 barras que |
//|   adelanta. Calentar() las repasa, acotadas a InpDesde, sin      |
//|   operar. Los indicadores se recalculan por barra con CopyXxx.   |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNTendencia = 10;                 // n_tendencia
input int      InpNAtr       = 22;                 // n_atr
input double   InpStopAtr    = 1.0531024678632779; // stop_atr
input double   InpFracRango  = 0.620471698734144;  // frac_rango
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

#define HORA_CIERRE_SESION 15
#define HORA_APERTURA_SESION 9

CTesisArnes arnes;

int    g_estado      = 0;            // raw_state con ffill: 1 dentro, 0 fuera
double g_entry_price = TESIS_VACIO;
double g_entry_atr   = TESIS_VACIO;
bool   g_caliente    = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   if(n <= 0) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE sobre el rango verdadero, terminando en `desp`.
bool AtrMediaSimple(const int desp, const int n, double &salida)
  {
   if(n <= 0) return(false);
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

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0)
      return(false);
   double cierre = iClose(_Symbol, _Period, desp);
   double alto   = iHigh(_Symbol, _Period, desp);
   double bajo   = iLow(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);

   MqlDateTime st;
   TimeToStruct(t, st);

   double sma = 0.0, atr = 0.0;
   bool hay_sma = MediaCierres(desp, InpNTendencia, sma);
   bool hay_atr = AtrMediaSimple(desp, InpNAtr, atr);

   double rango = alto - bajo;
   double pos = (rango > 0.0) ? (cierre - bajo) / rango : 0.0;

   entrada = (st.hour == HORA_CIERRE_SESION) && hay_sma && (cierre > sma)
             && (pos < InpFracRango);

   //--- raw_state: primero las entradas, despues las aperturas (el 0 gana).
   if(entrada)
      g_estado = 1;
   if(st.hour == HORA_APERTURA_SESION)
      g_estado = 0;

   //--- close/atr .where(entries).ffill(): el ffill salta los NaN del ATR.
   if(entrada)
     {
      g_entry_price = cierre;
      if(hay_atr)
         g_entry_atr = atr;
     }

   bool stop = (g_estado == 1) && !EsVacio(g_entry_atr) && !EsVacio(g_entry_price)
               && ((g_entry_price - cierre) > InpStopAtr * g_entry_atr);

   salida = (st.hour == HORA_APERTURA_SESION) || stop;
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
