//+------------------------------------------------------------------+
//| BREA_xauusd_4h_cad82c78.mq5                                      |
//| Continuacion de ruptura de Donchian de cierres con filtro de     |
//| pendiente de media larga en el oro 4h; sin maquina de estados:   |
//| sale por ruptura del minimo de exit_n barras o por caer bajo la  |
//| media larga.                                                      |
//|                                                                  |
//| NO HAY ESTADO PROPIO, NO HACE FALTA Calentar()                   |
//|   entries y exits son condiciones vectorizadas puras, sin bucle  |
//|   in_position/hold en el fuente (no hay parametro hold_max). El  |
//|   port recalcula todo con CopyXxx en cada barra.                 |
//|                                                                  |
//| donchian_high_prev Y donchian_low_prev VAN CON shift(1), LA      |
//| MEDIA LARGA Y SU PENDIENTE NO                                    |
//|   donchian_high_prev/low_prev: ventana que termina en desp+1.    |
//|   ma_long = close.rolling(ma_long).mean(): SIN shift, ventana    |
//|   que termina en la propia barra (desp). ma_slope = ma - ma.shift|
//|   (slope_lag): la resta usa la MISMA media evaluada slope_lag    |
//|   barras atras (ventana que termina en desp+slope_lag).          |
//|                                                                  |
//| LAS DOS SALIDAS SON INDEPENDIENTES Y CRUDAS                      |
//|   exits = exit_breakdown | exit_below_ma, cada una por su cuenta,|
//|   sin fillna adicional porque las comparaciones contra NaN ya    |
//|   dan False en pandas (ind["x"] > NaN y ind["x"] < NaN son       |
//|   ambas False).                                                  |
//|                                                                  |
//| Sin loop no hay params hold_max/entry conflict en el .md: 0.     |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 55;   // donchian_n
input int      InpMaLong    = 96;   // ma_long
input int      InpSlopeLag  = 13;   // slope_lag
input int      InpExitN     = 10;   // exit_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }
bool MinCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }
bool MediaCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0) return;

   double donHighPrev = 0.0;
   bool hayDonHigh = MaxCierresEn(2, InpDonchianN, donHighPrev);

   double donLowPrev = 0.0;
   bool hayDonLow = MinCierresEn(2, InpExitN, donLowPrev);

   double ma = 0.0;
   bool hayMa = MediaCierresEn(1, InpMaLong, ma);

   double maShift = 0.0;
   bool hayMaShift = MediaCierresEn(1 + InpSlopeLag, InpMaLong, maShift);

   bool breakout        = hayDonHigh && (c1 > donHighPrev);
   bool aboveMa         = hayMa && (c1 > ma);
   bool positiveSlope   = hayMa && hayMaShift && ((ma - maShift) > 0.0);

   bool entrada = breakout && aboveMa && positiveSlope;

   bool exitBreakdown = hayDonLow && (c1 < donLowPrev);
   bool exitBelowMa   = hayMa && (c1 < ma);

   bool salida = exitBreakdown || exitBelowMa;

   //--- Sin loop en el fuente: no hay conflicto reportado (0), la guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
