//+------------------------------------------------------------------+
//| TREN_xauusd_4h_c406ba01.mq5                                      |
//| Port de "Seguimiento de tendencia del oro con dimensionamiento   |
//| implicito por volatilidad: entrada solo con volatilidad          |
//| realizada bajo su mediana".                                       |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LOS RETORNOS SON LOGARITMICOS, como en TREN_xauusd_4h_f3b340b4.  |
//|                                                                  |
//| LA VENTANA DEL CUANTIL NO SE ENCOGE                               |
//|   `rolling(vol_lookback, min_periods=vol_lookback)`: min_periods |
//|   iguala la ventana, asi que o estan las 256 volatilidades o el  |
//|   umbral es NaN. Es lo contrario de TREN_xauusd_4h_83925c88,     |
//|   donde min_periods era menor y la ventana si crecia.             |
//|                                                                  |
//|   256 es PAR, asi que la mediana promedia los dos centrales.     |
//|                                                                  |
//| `realized_vol` SI TIENE min_periods POR DEFECTO                   |
//|   `log_ret.rolling(n_vol).std()` sin min_periods explicito usa   |
//|   la ventana entera, asi que es NaN hasta la barra n_vol.         |
//|                                                                  |
//| LA ENTRADA EXIGE `valid`; LA SALIDA NO                            |
//|   `entries` lleva `& valid` con las cuatro series. `exits` es    |
//|   `(close < sma_fast) | (vol > umbral & notna)`: la primera rama |
//|   vive sola en cuanto existe la media rapida, mucho antes que el |
//|   umbral. Portar la salida bajo el mismo `valid` retrasaria      |
//|   cientos de barras la primera salida.                            |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNFast       = 15;                  // media rapida (n_fast)
input int      InpNSlow       = 116;                 // media lenta (n_slow)
input int      InpNVol        = 30;                  // ventana de la volatilidad (n_vol)
input int      InpVolLookback = 256;                 // ventana de mediana y cuantil (vol_lookback)
input double   InpExitVolPct  = 0.7531622775062052;  // cuantil de salida (exit_vol_pct)
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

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

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
bool VolatilidadYUmbrales(double &vol_actual, double &med, double &umbral,
                          bool &hay_vol, bool &hay_umbral)
  {
   hay_vol = false; hay_umbral = false;
   int M = InpVolLookback + InpNVol + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, 1, M, c) != M) return(false);

   double lr[];
   ArrayResize(lr, M);
   lr[0] = 0.0;
   for(int k = 1; k < M; k++)
     {
      if(c[k - 1] <= 0.0 || c[k] <= 0.0) return(false);
      lr[k] = MathLog(c[k] / c[k - 1]);
     }

   double vol[];
   ArrayResize(vol, M);
   for(int k = 0; k < M; k++) vol[k] = 0.0;
   for(int k = InpNVol; k < M; k++)
     {
      double m = 0.0;
      for(int j = k - InpNVol + 1; j <= k; j++) m += lr[j];
      m /= InpNVol;
      double s2 = 0.0;
      for(int j = k - InpNVol + 1; j <= k; j++)
        {
         double d = lr[j] - m;
         s2 += d * d;
        }
      vol[k] = MathSqrt(s2 / (InpNVol - 1));
     }
   vol_actual = vol[M - 1];
   hay_vol = true;

   int desde = M - InpVolLookback;
   if(desde < InpNVol) return(true);          // hay volatilidad pero no umbral

   double muestra[];
   ArrayResize(muestra, InpVolLookback);
   for(int k = desde; k < M; k++)
      muestra[k - desde] = vol[k];

   ArraySort(muestra);
   med    = MedianaDe(muestra, InpVolLookback);
   umbral = CuantilLineal(muestra, InpVolLookback, InpExitVolPct);
   hay_umbral = true;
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

   double sma_fast, sma_slow;
   bool hay_fast = MediaCierres(1, InpNFast, sma_fast);
   bool hay_slow = MediaCierres(1, InpNSlow, sma_slow);

   double vol = 0.0, med = 0.0, umbral = 0.0;
   bool hay_vol = false, hay_umbral = false;
   VolatilidadYUmbrales(vol, med, umbral, hay_vol, hay_umbral);

   // `valid` de la entrada: las cuatro series.
   bool valido = hay_fast && hay_slow && hay_vol && hay_umbral;

   bool entrada = valido
                  && cierre > sma_slow
                  && sma_fast > sma_slow
                  && vol < med;

   // La salida NO comparte el `valid`: la rama de la media vive sola.
   bool salida = (hay_fast && cierre < sma_fast)
                 || (hay_umbral && hay_vol && vol > umbral);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
