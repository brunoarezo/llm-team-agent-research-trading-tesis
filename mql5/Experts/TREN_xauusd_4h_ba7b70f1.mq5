//+------------------------------------------------------------------+
//| TREN_xauusd_4h_ba7b70f1.mq5                                      |
//| Continuacion de tendencia en el oro 4h: cierre sobre las dos     |
//| medias, pendiente positiva de la lenta y retroceso poco profundo |
//| respecto a la rapida medido en ATR.                              |
//|                                                                  |
//| LAS DOS SENALES SON CRUDAS                                       |
//|   No hay bucle ni estado: entradas y salidas son series          |
//|   booleanas. El motor filtra por posicion. 1.829 entradas y      |
//|   7.589 salidas para 313 operaciones.                            |
//|                                                                  |
//| EL RETROCESO ES UN TECHO, NO UN SUELO                            |
//|   `dist_to_fast < pullback_atr * atr` con                        |
//|   `dist_to_fast = close - sma_fast`: exige que el cierre NO este |
//|   demasiado por ENCIMA de la media rapida. Junto con             |
//|   `close >= sma_fast` deja una banda entre la media y la media   |
//|   mas k*ATR. El umbral es estricto y la banda inferior es `>=`.  |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, NO WILDER                 |
//|   `tr.rolling(atr_n).mean()`, ventana que INCLUYE la barra 1.    |
//|                                                                  |
//| LA PENDIENTE COMPARA CONTRA SU VALOR slope_lookback ATRAS        |
//|   `sma_slow - sma_slow.shift(slope_lookback)`: entra con `> 0`,  |
//|   sale con `<= 0`. Sin media lenta atrasada no hay ninguna de    |
//|   las dos (NaN <= 0 es False en pandas).                         |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNFast         = 28;                  // n_fast
input int      InpNSlow         = 105;                 // n_slow
input int      InpSlopeLookback = 10;                  // slope_lookback
input double   InpPullbackAtr   = 1.4641148662122692;  // pullback_atr
input int      InpAtrN          = 16;                  // atr_n
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Media SIMPLE del True Range de `n` barras terminando en `desp`.
bool AtrMedia(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double s = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      s += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double rapida = 0.0, lenta = 0.0, lenta_prev = 0.0, atr = 0.0;
   bool hay_rap   = Media(1, InpNFast, rapida);
   bool hay_lenta = Media(1, InpNSlow, lenta);
   bool hay_prev  = Media(1 + InpSlopeLookback, InpNSlow, lenta_prev);
   bool hay_atr   = AtrMedia(1, InpAtrN, atr);

   bool pendiente_pos  = hay_lenta && hay_prev && ((lenta - lenta_prev) > 0.0);
   bool pendiente_pana = hay_lenta && hay_prev && ((lenta - lenta_prev) <= 0.0);

   bool tendencia   = hay_lenta && (c1 > lenta);
   bool sobre_rapida = hay_rap && (c1 >= rapida);
   bool retroceso   = hay_rap && hay_atr && ((c1 - rapida) < InpPullbackAtr * atr);

   bool entrada = tendencia && pendiente_pos && sobre_rapida && retroceso;

   bool perdio_rapida = hay_rap && (c1 < rapida);
   bool salida = perdio_rapida || pendiente_pana;

   //--- Conflicto: 0 barras. La guarda queda igual, por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
