//+------------------------------------------------------------------+
//| TREN_btcusd_2h_c40f10f3.mq5                                      |
//| Ruptura de canal con filtro de participacion de volumen en        |
//| btcusd. Todas las comparaciones usan el cierre de la barra         |
//| ANTERIOR a la que decide, no el de la barra actual.                |
//|                                                                   |
//| TODO SE REFERENCIA A close(desp+1), NO close(desp)                 |
//|   El fuente compara `close_prev = close.shift(1)` contra canales   |
//|   que a su vez excluyen esa misma barra (shift(2) para los         |
//|   canales de ruptura y salida, shift(1) para el volumen y la        |
//|   tendencia). Si se incluyera la barra que decide dentro de su      |
//|   propio canal, `close_prev > high` seria casi imposible.           |
//|                                                                   |
//| EL CANAL DE RUPTURA Y EL DE SALIDA EXCLUYEN DOS BARRAS              |
//|   `high.shift(2).rolling(canal_n).max()` y                         |
//|   `low.shift(2).rolling(salida_n).min()`: ventana que termina en    |
//|   la barra de hace DOS posiciones (desp+2), no una.                 |
//|                                                                   |
//| SIN ESTADO PROPIO: todo se recalcula con CopyXxx en cada barra,    |
//|   no hace falta Calentar().                                        |
//|                                                                   |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCanalN     = 20;                   // canal_n
input double   InpVolMult    = 1.5039143179599361;   // vol_mult
input int      InpVolN       = 18;                    // vol_n
input int      InpTendenciaN = 42;                    // tendencia_n
input int      InpSalidaN    = 22;                     // salida_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaximoHighs(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   double v = h[0];
   for(int k = 1; k < n; k++) if(h[k] > v) v = h[k];
   salida = v;
   return(true);
  }

bool MinimoLows(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   double v = l[0];
   for(int k = 1; k < n; k++) if(l[k] < v) v = l[k];
   salida = v;
   return(true);
  }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double close_prev  = iClose(_Symbol, _Period, 2);
   long   volume_prev = iVolume(_Symbol, _Period, 2);
   if(close_prev <= 0.0)
      return;

   double channel_high = 0.0, channel_low = 0.0, vol_avg = 0.0, trend_avg = 0.0;
   bool hay_high  = MaximoHighs(3, InpCanalN, channel_high);
   bool hay_low   = MinimoLows(3, InpSalidaN, channel_low);
   bool hay_vol   = MediaVolumen(2, InpVolN, vol_avg);
   bool hay_trend = Media(2, InpTendenciaN, trend_avg);

   bool breakout      = hay_high && (close_prev > channel_high);
   bool participation = hay_vol  && ((double)volume_prev > (InpVolMult * vol_avg));
   bool slope_filter  = hay_trend && (close_prev > trend_avg);
   bool entrada = breakout && participation && slope_filter;

   bool trailing_exit = hay_low   && (close_prev < channel_low);
   bool trend_exit     = hay_trend && (close_prev < trend_avg);
   bool salida = trailing_exit || trend_exit;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
