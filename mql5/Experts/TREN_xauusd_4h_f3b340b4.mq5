//+------------------------------------------------------------------+
//| TREN_xauusd_4h_f3b340b4.mq5                                      |
//| Port de "Dimensionamiento por volatilidad inversa en el          |
//| seguimiento de tendencia del oro: solo entrar cuando la          |
//| volatilidad realizada esta por debajo de su mediana".             |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LOS RETORNOS SON LOGARITMICOS                                     |
//|   `np.log(close / close.shift(1))`, no `pct_change()`. Sobre     |
//|   barras de 4h la diferencia es pequeña, pero la desviacion      |
//|   entra en una comparacion contra su propia mediana y ahi los    |
//|   empates se deciden por muy poco.                                |
//|                                                                  |
//| LA EMA NO TIENE min_periods                                       |
//|   `close.ewm(span=L, adjust=False).mean()` sin min_periods es    |
//|   valida desde la PRIMERA barra. Asi que `close < ema` puede     |
//|   disparar la salida desde el arranque, mucho antes de que       |
//|   existan la volatilidad o su mediana.                            |
//|                                                                  |
//|   Se mantiene incremental, como en TREN_ni225_4h_818d1548: es lo |
//|   que hace pandas y evita recalcular cientos de barras por barra.|
//|                                                                  |
//| MEDIANA Y CUANTIL SOBRE LA MISMA VENTANA DE VOLATILIDAD          |
//|   `rolling(559, min_periods=559)`: aqui min_periods IGUALA la    |
//|   ventana, asi que —al contrario que en TREN_xauusd_4h_83925c88— |
//|   la ventana NO se encoge al principio: o estan las 559 o es NaN.|
//|                                                                  |
//|   Mediana de ventana impar: el elemento central. 559 es impar.   |
//|   El cuantil usa la interpolacion lineal de pandas, q*(n-1).     |
//|                                                                  |
//| SIN `valid` EXPLICITO                                             |
//|   Las comparaciones con NaN dan False, asi que la entrada se     |
//|   apaga sola; la salida se reduce a `close < ema`, que si existe.|
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpL         = 142;                  // span de la EMA (L)
input int      InpV         = 86;                   // ventana de la volatilidad (V)
input int      InpVolWindow = 559;                  // ventana de mediana y cuantil (vol_window)
input double   InpExitPct   = 0.8492930226847365;   // cuantil de salida (exit_pct)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

double ema          = 0.0;
bool   ema_sembrada = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| `quantile(q)` con interpolation='linear' sobre muestra ordenada. |
//+------------------------------------------------------------------+
double CuantilLineal(const double &orden[], const int n, const double q)
  {
   if(n <= 0) return(0.0);
   if(n == 1) return(orden[0]);
   double pos = q * (n - 1);
   int    lo  = (int)MathFloor(pos);
   double fr  = pos - lo;
   if(lo >= n - 1) return(orden[n - 1]);
   return(orden[lo] + fr * (orden[lo + 1] - orden[lo]));
  }

double MedianaDe(const double &orden[], const int n)
  {
   int m = n / 2;
   return((n % 2 == 0) ? (orden[m - 1] + orden[m]) / 2.0 : orden[m]);
  }

//+------------------------------------------------------------------+
//| Volatilidad de la barra 1, su mediana y su cuantil.              |
//+------------------------------------------------------------------+
bool VolatilidadYUmbrales(double &vol_actual, double &med, double &umbral)
  {
   int M = InpVolWindow + InpV + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, 1, M, c) != M) return(false);

   // Retornos LOGARITMICOS.
   double lr[];
   ArrayResize(lr, M);
   lr[0] = 0.0;
   for(int k = 1; k < M; k++)
     {
      if(c[k - 1] <= 0.0 || c[k] <= 0.0) return(false);
      lr[k] = MathLog(c[k] / c[k - 1]);
     }

   // Desviacion muestral (ddof=1) de V retornos; valida desde k = V.
   double vol[];
   ArrayResize(vol, M);
   for(int k = 0; k < M; k++) vol[k] = 0.0;
   for(int k = InpV; k < M; k++)
     {
      double m = 0.0;
      for(int j = k - InpV + 1; j <= k; j++) m += lr[j];
      m /= InpV;
      double s2 = 0.0;
      for(int j = k - InpV + 1; j <= k; j++)
        {
         double d = lr[j] - m;
         s2 += d * d;
        }
      vol[k] = MathSqrt(s2 / (InpV - 1));
     }

   vol_actual = vol[M - 1];

   // min_periods IGUALA la ventana: o estan las 559 o no hay umbral.
   double muestra[];
   ArrayResize(muestra, InpVolWindow);
   int desde = M - InpVolWindow;
   if(desde < InpV) return(false);
   for(int k = desde; k < M; k++)
      muestra[k - desde] = vol[k];

   ArraySort(muestra);
   med    = MedianaDe(muestra, InpVolWindow);
   umbral = CuantilLineal(muestra, InpVolWindow, InpExitPct);
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   // EMA incremental: sin min_periods, valida desde la primera barra.
   if(!ema_sembrada)
     {
      ema = cierre;
      ema_sembrada = true;
     }
   else
     {
      double a = 2.0 / (InpL + 1.0);
      ema = a * cierre + (1.0 - a) * ema;
     }

   double vol, med, umbral;
   bool hay_vol = VolatilidadYUmbrales(vol, med, umbral);

   bool tendencia_alza  = cierre > ema;
   bool tendencia_baja  = cierre < ema;
   bool vol_baja        = hay_vol && vol < med;
   bool vol_alta        = hay_vol && vol > umbral;

   bool entrada = tendencia_alza && vol_baja;
   // Sin umbral todavia, la salida se reduce a perder la EMA.
   bool salida  = tendencia_baja || vol_alta;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
