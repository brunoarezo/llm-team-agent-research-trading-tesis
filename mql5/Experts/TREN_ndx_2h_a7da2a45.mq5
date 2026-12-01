//+------------------------------------------------------------------+
//| TREN_ndx_2h_a7da2a45.mq5                                         |
//| Continuacion de tendencia por ruptura de Donchian larga en el    |
//| Nasdaq con filtro de pendiente.                                  |
//|                                                                  |
//| EL DESPLAZAMIENTO DE LA PENDIENTE ES UN COCIENTE                 |
//|   `slope_lag = max(1, trend_n // slope_lag_div)` = 63 // 4 = 15. |
//|   `slope_lag_div` NO es el desplazamiento: es su divisor. Usarlo |
//|   directo daria una pendiente de 4 barras en vez de 15.          |
//|                                                                  |
//| AQUI EL CANAL SI ES DE MAXIMOS Y MINIMOS                         |
//|   `high.rolling(don_n).max()` y `low.rolling(exit_n).min()`.     |
//|   Sus dos hermanas de oro —1a7b356b y 8381c1e7— lo hacen con     |
//|   CIERRES. Mismo nombre, canal distinto: el de cierres es        |
//|   siempre mas estrecho y dispara antes.                          |
//|                                                                  |
//| TODO ES VECTORIAL: entradas y salidas crudas, sin maquina de     |
//| estados. El motor decide, y el arnes hace lo mismo.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonN        = 32;   // don_n
input int      InpTrendN      = 63;   // trend_n
input int      InpSlopeLagDiv = 4;    // slope_lag_div (DIVISOR)
input int      InpExitN       = 38;   // exit_n
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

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

//--- Maximo y minimo de `n` CIERRES terminando en `desp`. Ver la cabecera:
//--- estas estrategias hacen el canal con cierres, no con extremos.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   int lag = (int)MathMax(1, InpTrendN / InpSlopeLagDiv);

   double don_hi = 0.0, don_lo = 0.0, ma = 0.0, ma_lag = 0.0;
   bool hay_hi  = MaxAltos(2, InpDonN, don_hi);
   bool hay_lo  = MinBajos(2, InpExitN, don_lo);
   bool hay_ma  = Media(1, InpTrendN, ma);
   bool hay_lag = Media(1 + lag, InpTrendN, ma_lag);

   bool entrada = hay_hi && hay_ma && hay_lag
                  && cierre > don_hi && cierre > ma && (ma - ma_lag) > 0.0;

   bool salida = (hay_lo && cierre < don_lo) || (hay_ma && cierre < ma);

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
