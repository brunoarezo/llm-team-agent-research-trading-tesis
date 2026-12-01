//+------------------------------------------------------------------+
//| TREN_xauusd_4h_59e98d19.mq5                                      |
//| Seguimiento de tendencia del oro: cruce alcista del cierre sobre |
//| una media rapida, con la rapida sobre la lenta y la lenta con    |
//| pendiente positiva. Salida por perdida de la media rapida o por  |
//| plazo maximo.                                                    |
//|                                                                  |
//| EL CRUCE COMPARA AYER CONTRA HOY                                  |
//|   `(close_prev <= fast_ma_prev) & (close > fast_ma)`: ayer el     |
//|   cierre estaba por debajo o igual a su media rapida de ayer, y  |
//|   hoy el cierre supera la media rapida de HOY.                    |
//|                                                                  |
//| LA PENDIENTE DE LA LENTA SE MIDE CONTRA `slope_lookback` BARRAS   |
//|   ATRAS, NO CONTRA LA BARRA ANTERIOR                              |
//|   `slow_ma - slow_ma.shift(slope_lookback) > 0`.                  |
//|                                                                  |
//| EL PLAZO CUENTA BARRAS EN POSICION, EMPEZANDO EN 1                |
//|   igual que TREN_xauusd_4h_1491548b: se incrementa antes de       |
//|   comprobar la salida.                                            |
//|                                                                  |
//| ENTRADAS Y SALIDAS SALEN DE LA MISMA MAQUINA DE ESTADOS if/else:  |
//| 0 conflictos.                                                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaFast        = 19;    // ma_fast
input int      InpMaSlow        = 200;   // ma_slow
input int      InpSlopeLookback = 22;    // slope_lookback
input int      InpHoldMax       = 125;   // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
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
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0 || c2 <= 0.0)
      return;

   double fast_ma = 0.0, slow_ma = 0.0, slow_ma_prev = 0.0, fast_ma_prev = 0.0;
   bool hay_fm  = Media(1, InpMaFast, fast_ma);
   bool hay_sm  = Media(1, InpMaSlow, slow_ma);
   bool hay_smp = Media(1 + InpSlopeLookback, InpMaSlow, slow_ma_prev);
   bool hay_fmp = Media(2, InpMaFast, fast_ma_prev);

   bool cross_up      = hay_fmp && hay_fm && (c2 <= fast_ma_prev) && (c1 > fast_ma);
   bool trend_up       = hay_fm && hay_sm && (fast_ma > slow_ma);
   bool slope_positive = hay_sm && hay_smp && (slow_ma > slow_ma_prev);
   bool cond_entrada    = cross_up && trend_up && slope_positive;

   bool exit_signal = hay_fm && (c1 < fast_ma);

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      if(exit_signal || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }
   else
     {
      if(cond_entrada)
        { entrada = true; dentro = true; barras = 0; }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
