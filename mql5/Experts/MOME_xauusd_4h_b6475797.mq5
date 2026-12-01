//+------------------------------------------------------------------+
//| MOME_xauusd_4h_b6475797.mq5                                      |
//| Continuacion en el oro en 4h tras ruptura del maximo de cierres  |
//| de break_n barras, con pendiente positiva de la SMA larga y      |
//| cierre en el tercio alto de su rango. Sale bajo el minimo de     |
//| cierres de exit_n barras, bajo la SMA larga o por plazo.         |
//|                                                                  |
//| LOS CANALES SON DE CIERRES Y EXCLUYEN LA BARRA ACTUAL            |
//|   `close.shift(1).rolling(break_n).max()` y                      |
//|   `close.shift(1).rolling(exit_n).min()`: cierres, no maximos ni |
//|   minimos, de las barras 2..n+1.                                 |
//|                                                                  |
//| LA PENDIENTE COMPARA LA SMA CON ELLA MISMA slope_n BARRAS ATRAS  |
//|   `sma_slow > sma_slow.shift(slope_n)`: la SMA de `slow` cierres |
//|   terminando en 1 contra la que termina en 1 + slope_n.          |
//|                                                                  |
//| UN RANGO NULO DA POSICION 0, NO NaN                              |
//|   `(close - low) / rng.replace(0, nan)` y luego `fillna(0.0)`:   |
//|   con high == low la barra no supera el 0,66 y no entra.         |
//|   El 0,66 esta fijo en el fuente y la comparacion es `>=`.       |
//|                                                                  |
//| if/else: la barra de salida no entra. Conflictos segun el .md: 0.|
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpBreakN  = 55;                 // break_n
input int      InpSlow    = 179;                // slow
input int      InpSlopeN  = 54;                 // slope_n
input int      InpExitN   = 9;                  // exit_n
input int      InpHoldMax = 22;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

//--- Fijo en el fuente, no es un parametro.
#define TERCIO_ALTO 0.66

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Maximo o minimo de `n` cierres terminando en `desp`.
bool ExtremoCierres(const int desp, const int n, const bool mayor, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = mayor ? c[ArrayMaximum(c)] : c[ArrayMinimum(c)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double hi_break = 0.0, lo_exit = 0.0, sma_slow = 0.0, sma_shift = 0.0;
   bool hay_break = ExtremoCierres(2, InpBreakN, true,  hi_break);   // shift(1)
   bool hay_exit  = ExtremoCierres(2, InpExitN,  false, lo_exit);    // shift(1)
   bool hay_slow  = Media(1, InpSlow, sma_slow);
   bool hay_shift = Media(1 + InpSlopeN, InpSlow, sma_shift);

   double rng = alto - bajo;
   double close_position = (rng != 0.0) ? (cierre - bajo) / rng : 0.0;

   //--- Mascaras crudas; NaN de pandas = false.
   bool breakout       = hay_break && cierre > hi_break;
   bool slope_positive = hay_slow && hay_shift && sma_slow > sma_shift;
   bool upper_third    = close_position >= TERCIO_ALTO;
   bool raw_entry      = breakout && slope_positive && upper_third;

   bool raw_exit_channel = hay_exit && cierre < lo_exit;
   bool raw_exit_trend   = hay_slow && cierre < sma_slow;

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      if(raw_exit_channel || raw_exit_trend || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }
   else if(raw_entry)
     { entrada = true; dentro = true; barras = 0; }

   //--- Conflicto: 0 barras segun el .md. Guarda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
