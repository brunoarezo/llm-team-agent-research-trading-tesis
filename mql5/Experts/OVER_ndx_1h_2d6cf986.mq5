//+------------------------------------------------------------------+
//| OVER_ndx_1h_2d6cf986.mq5                                         |
//| Prima de sobrenoche del Nasdaq con freno tras una racha alcista  |
//| de varias noches seguidas.                                       |
//|                                                                  |
//| LA RACHA SUMA NOCHES, NO BARRAS                                  |
//|   `overnight_only[is_open_bar].rolling(n_noches).sum()`: la      |
//|   ventana movil corre sobre la serie REDUCIDA a una observacion  |
//|   por noche. Tres noches son tres dias de reloj, no tres barras.  |
//|                                                                  |
//|   Cada noche vale `log(close_apertura / ultimo_cierre)`, con el   |
//|   ultimo cierre de contado propagado hacia adelante.              |
//|                                                                  |
//| LAS HORAS SON FIJAS: 20 el cierre del contado, 15 la reapertura. |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA ULTIMA SENAL, NO DESDE LA POSICION      |
//|   `bars_since_entry` sale de un `cumsum` de grupos: se reinicia   |
//|   en cada SENAL de entrada, haya abierto el motor o no. Un       |
//|   contador ligado a la posicion daria otra cosa en cuanto una    |
//|   senal cayera estando ya dentro.                                 |
//|                                                                  |
//| Y NO SE SALE HASTA QUE HUBO UNA PRIMERA ENTRADA                  |
//|   `hay_posicion_previa = entry_id > 0`. Sin eso, las barras de   |
//|   apertura del principio de la serie emitirian salidas antes de  |
//|   que existiera ninguna senal.                                    |
//|                                                                  |
//| LA BARRA QUE ENTRA NO SALE: el fuente escribe `& (~entries)`.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNNoches    = 3;                   // n_noches
input double   InpUmbralAgot = 1.0252759837208756;  // umbral_agotamiento
input int      InpAtrN       = 6;                   // atr_n
input int      InpHoldBars   = 28;                  // hold_bars
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

#define HORA_CIERRE   20
#define HORA_APERTURA 15

CTesisArnes arnes;

double g_ultimo_cierre = 0.0;
bool   g_hay_cierre = false;

//--- Retornos de las ultimas noches, uno por noche.
double g_noches[];
int    g_nnoches = 0;
double g_racha = 0.0;
bool   g_hay_racha = false;

int  g_desde = -1;      // barras desde la ultima SENAL de entrada
bool g_hubo  = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en la barra `desp`.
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

void EmpujarNoche(const double v)
  {
   if(g_nnoches < InpNNoches)
     {
      ArrayResize(g_noches, g_nnoches + 1);
      g_noches[g_nnoches] = v; g_nnoches++;
     }
   else
     {
      for(int k = 1; k < g_nnoches; k++) g_noches[k - 1] = g_noches[k];
      g_noches[g_nnoches - 1] = v;
     }
   if(g_nnoches >= InpNNoches)
     {
      double s = 0.0;
      for(int k = 0; k < g_nnoches; k++) s += g_noches[k];
      g_racha = s; g_hay_racha = true;
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   //--- Una observacion POR NOCHE, en la barra de reapertura.
   if(t.hour == HORA_APERTURA && g_hay_cierre && g_ultimo_cierre > 0.0)
      EmpujarNoche(MathLog(cierre / g_ultimo_cierre));

   if(g_desde >= 0)
      g_desde++;

   double atr = 0.0;
   bool hay_atr = AtrSimple(1, InpAtrN, atr);

   bool entrada = false;
   if(t.hour == HORA_CIERRE && g_hay_racha && hay_atr && cierre > 0.0)
     {
      double atr_pct = atr / cierre;
      //--- Entra SALVO que la racha supere el umbral: es un freno.
      if(!(g_racha > InpUmbralAgot * atr_pct))
         entrada = true;
     }

   bool salida = false;
   if(!entrada && g_hubo)
     {
      if(t.hour == HORA_APERTURA || (g_desde >= 0 && g_desde >= InpHoldBars))
         salida = true;
     }

   if(entrada)
     { g_desde = 0; g_hubo = true; }

   //--- El ultimo cierre de contado se actualiza DESPUES de decidir: la barra
   //--- de cierre no puede usarse a si misma como referencia de su noche.
   if(t.hour == HORA_CIERRE)
     { g_ultimo_cierre = cierre; g_hay_cierre = true; }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
