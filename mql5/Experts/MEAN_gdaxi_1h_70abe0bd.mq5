//+------------------------------------------------------------------+
//| MEAN_gdaxi_1h_70abe0bd.mq5                                       |
//| Reversion a la media en gdaxi: compra de la caida de n_bars      |
//| barras con volumen por debajo de su mediana de 480 barras y sin  |
//| hacer un nuevo minimo, suelta al cruzar la media de 2*n_bars o   |
//| a las hold_max.                                                   |
//|                                                                  |
//| LA MEDIANA DE vol_sum ES DE VENTANA 480 CON min_periods=n_bars*3 |
//|   `vol_sum.rolling(480, min_periods=n_bars*3).median()`. No es   |
//|   "480 o nada": cerca del arranque usa los valores de vol_sum    |
//|   disponibles (los que ya tienen su propia ventana de n_bars     |
//|   completa) mientras haya al menos n_bars*3.                     |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN FILTRADAS POR ESTADO (0 conflictos: el    |
//| fuente solo marca una u otra segun `in_position`).                |
//|                                                                  |
//| ESTADO PROPIO (posicion y barras en curso): HACE FALTA            |
//| Calentar() sobre la historia desde InpDesde.                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

#define VENTANA_MEDIANA 480   // bars_per_session(24) * sessions(20), fijo

input int      InpNBars    = 4;                    // n_bars
input double   InpDropMult = 1.9805963469470214;   // drop_mult
input int      InpAtrN     = 13;                   // atr_n
input double   InpVolRatio = 0.41773939774453805;  // vol_ratio
input int      InpHoldMax  = 60;                   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_posicion = false;
int  g_bars_in_trade = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimpleAt(const int desp, const int n, double &salida)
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

//--- Suma de `n` volumenes de tics terminando en `desp`.
bool VolSumAt(const int desp, const int n, double &out)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   out = s;
   return(true);
  }

//--- Mediana de vol_sum(n_bars) sobre una ventana de hasta 480 barras
//--- que terminan en `desp`, exigiendo al menos n_bars*3 valores
//--- definidos (no NaN) dentro de ella.
bool MedianaVolSumAt(const int desp, double &out)
  {
   int minp = InpNBars * 3;
   double vals[];
   ArrayResize(vals, VENTANA_MEDIANA);
   int cnt = 0;
   for(int k = 0; k < VENTANA_MEDIANA; k++)
     {
      if(iTime(_Symbol, _Period, desp + k) == 0) break;
      double vs;
      if(VolSumAt(desp + k, InpNBars, vs))
        {
         vals[cnt] = vs;
         cnt++;
        }
     }
   if(cnt < minp) return(false);
   double tmp[];
   ArrayResize(tmp, cnt);
   for(int k = 0; k < cnt; k++) tmp[k] = vals[k];
   ArraySort(tmp);
   out = (cnt % 2 == 1) ? tmp[cnt / 2] : 0.5 * (tmp[cnt / 2 - 1] + tmp[cnt / 2]);
   return(true);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double c_lb = iClose(_Symbol, _Period, desp + InpNBars);
   bool hay_ret = (c_lb > 0.0);
   double ret_n = hay_ret ? (c1 / c_lb - 1.0) : 0.0;

   double atr;
   bool hay_atr = AtrSimpleAt(desp, InpAtrN, atr);

   double vol_sum;
   bool hay_vol_sum = VolSumAt(desp, InpNBars, vol_sum);

   double median_vol_sum;
   bool hay_median = MedianaVolSumAt(desp, median_vol_sum);

   double rolling_min_buf[];
   bool hay_min = (CopyLow(_Symbol, _Period, desp, InpNBars, rolling_min_buf) == InpNBars);
   double rolling_min = hay_min ? rolling_min_buf[ArrayMinimum(rolling_min_buf)] : 0.0;

   double sma_exit;
   bool hay_sma_exit = Media(desp, InpNBars * 2, sma_exit);

   bool cond_drop = hay_ret && hay_atr && (ret_n < (-InpDropMult * atr / c1));
   bool cond_low_vol = hay_vol_sum && hay_median && (vol_sum < (InpVolRatio * median_vol_sum));
   bool cond_not_new_low = hay_min && (c1 > rolling_min);

   bool entry_signal = cond_drop && cond_low_vol && cond_not_new_low;
   bool exit_signal_cond = hay_sma_exit && (c1 > sma_exit);

   if(!g_en_posicion)
     {
      if(entry_signal)
        {
         entrada = true;
         g_en_posicion = true;
         g_bars_in_trade = 0;
        }
     }
   else
     {
      g_bars_in_trade++;
      if(exit_signal_cond || g_bars_in_trade >= InpHoldMax)
        {
         salida = true;
         g_en_posicion = false;
         g_bars_in_trade = 0;
        }
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("MEAN_70abe0bd: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
         g_en_posicion, ")");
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
   if(!Procesar(1, entrada, salida))
      return;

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
