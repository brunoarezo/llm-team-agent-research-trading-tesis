//+------------------------------------------------------------------+
//| TREN_xauusd_4h_83925c88.mq5                                      |
//| Port de "Seguimiento de tendencia en el oro con rebalanceo       |
//| diario fijo y filtro de volatilidad realizada".                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| ES EL PRIMER PORT CON CUANTIL MOVIL, Y AHI ESTA TODO EL RIESGO   |
//|                                                                  |
//|   umbral = realized_vol.rolling(570, min_periods=34).quantile(q) |
//|                                                                  |
//|   Hay que replicar tres cosas de pandas, y fallar cualquiera     |
//|   mueve el umbral y con el las señales:                          |
//|                                                                  |
//|   1) INTERPOLACION LINEAL. `quantile` usa por defecto            |
//|      interpolation='linear': sobre la muestra ORDENADA de n      |
//|      valores, la posicion es q*(n-1) —no q*n ni (n+1)*q— y el    |
//|      resultado interpola entre los dos vecinos con la parte      |
//|      fraccionaria. Tomar el elemento mas cercano da otro numero. |
//|                                                                  |
//|   2) LA VENTANA SE ENCOGE AL PRINCIPIO. Con min_periods=34, en   |
//|      cuanto hay 34 volatilidades validas ya se calcula el        |
//|      cuantil, sobre las que haya —no sobre 570—. Exigir la       |
//|      ventana llena retrasaria el arranque cientos de barras.     |
//|                                                                  |
//|   3) LOS NaN NO CUENTAN. `realized_vol` es NaN durante su propio |
//|      calentamiento y esos huecos no entran ni en el conteo ni en |
//|      la muestra ordenada.                                         |
//|                                                                  |
//| LA DESVIACION ES LA MUESTRAL, ddof=1                              |
//|   `Series.std()` divide por n-1. Con ddof=0 la volatilidad sale  |
//|   sistematicamente menor, el umbral tambien, y `low_vol` cambia. |
//|                                                                  |
//| DOS UMBRALES DISTINTOS SOBRE LA MISMA SERIE                       |
//|   Entrada con el cuantil 79,83 y salida con el 80,25. Estan tan  |
//|   cerca que da la tentacion de unificarlos: no se hace, son dos  |
//|   parametros que el optimizador movio por separado.               |
//|                                                                  |
//| `valid` NO APAGA LA SALIDA ENTERA, PERO CASI                      |
//|   `exits = (below_sma | high_vol).fillna(False) & valid`. El     |
//|   `& valid` va DESPUES del fillna, asi que durante el            |
//|   calentamiento la salida queda apagada. Igual que la entrada.   |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpSmaN        = 146;                  // media de tendencia (sma_n)
input int      InpVolN        = 34;                   // ventana de la volatilidad (vol_n)
input double   InpVolPct      = 79.83379194514622;    // cuantil de entrada (vol_pct)
input int      InpVolLookback = 570;                  // ventana del cuantil (vol_lookback)
input double   InpExitVolPct  = 80.24712191614788;    // cuantil de salida (exit_vol_pct)
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| `Series.quantile(q)` con interpolation='linear' sobre una        |
//| muestra YA ORDENADA de `n` valores.                               |
//+------------------------------------------------------------------+
double CuantilLineal(const double &ordenada[], const int n, const double q)
  {
   if(n <= 0) return(0.0);
   if(n == 1) return(ordenada[0]);

   double pos = q * (n - 1);          // q*(n-1), no q*n
   int    lo  = (int)MathFloor(pos);
   double fr  = pos - lo;
   if(lo >= n - 1) return(ordenada[n - 1]);
   return(ordenada[lo] + fr * (ordenada[lo + 1] - ordenada[lo]));
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   // Cierres necesarios: la ventana del cuantil (570 volatilidades), mas la
   // ventana de cada volatilidad (34 retornos), mas uno para el primer retorno.
   int necesarios = InpVolLookback + InpVolN + 1;

   double c[];
   int got = CopyClose(_Symbol, _Period, 1, necesarios, c);
   if(got <= 0)
      return;
   // c[] va de vieja a reciente: c[got-1] es la barra 1, la ultima cerrada.

   double cierre = c[got - 1];
   if(cierre == 0.0)
      return;

   // --- sma: close.rolling(sma_n).mean(), INCLUYE la barra que decide -----
   if(got < InpSmaN)
      return;                        // sma es NaN -> `valid` falso
   double suma = 0.0;
   for(int k = got - InpSmaN; k < got; k++)
      suma += c[k];
   double sma = suma / InpSmaN;

   // --- retornos: close.pct_change() --------------------------------------
   double ret[];
   ArrayResize(ret, got);
   ret[0] = 0.0;                     // NaN en pandas; no se usa
   for(int k = 1; k < got; k++)
      ret[k] = (c[k - 1] != 0.0) ? c[k] / c[k - 1] - 1.0 : 0.0;

   // --- volatilidad realizada: ret.rolling(vol_n).std(), ddof=1 -----------
   // Valida a partir de k = vol_n, porque ret[0] es NaN.
   double vol[];
   ArrayResize(vol, got);
   bool hay_vol[];
   ArrayResize(hay_vol, got);
   for(int k = 0; k < got; k++) { vol[k] = 0.0; hay_vol[k] = false; }

   for(int k = InpVolN; k < got; k++)
     {
      double m = 0.0;
      for(int j = k - InpVolN + 1; j <= k; j++)
         m += ret[j];
      m /= InpVolN;

      double s2 = 0.0;
      for(int j = k - InpVolN + 1; j <= k; j++)
        {
         double d = ret[j] - m;
         s2 += d * d;
        }
      vol[k]     = MathSqrt(s2 / (InpVolN - 1));   // ddof=1
      hay_vol[k] = true;
     }

   if(!hay_vol[got - 1])
      return;                        // realized_vol es NaN -> `valid` falso
   double vol_actual = vol[got - 1];

   // --- muestra del cuantil: las ultimas `vol_lookback` volatilidades ------
   // La ventana se encoge al principio y los NaN no entran.
   int desde = got - InpVolLookback;
   if(desde < 0) desde = 0;

   double muestra[];
   ArrayResize(muestra, got);
   int n_q = 0;
   for(int k = desde; k < got; k++)
      if(hay_vol[k])
        {
         muestra[n_q] = vol[k];
         n_q++;
        }
   ArrayResize(muestra, n_q);

   if(n_q < InpVolN)
      return;                        // min_periods=vol_n -> umbral NaN

   ArraySort(muestra);                // ascendente

   double umbral_entrada = CuantilLineal(muestra, n_q, InpVolPct / 100.0);
   double umbral_salida  = CuantilLineal(muestra, n_q, InpExitVolPct / 100.0);

   // --- señales ------------------------------------------------------------
   bool above_sma = cierre > sma;
   bool below_sma = cierre < sma;
   bool low_vol   = vol_actual < umbral_entrada;
   bool high_vol  = vol_actual > umbral_salida;

   // Llegar hasta aqui YA implica `valid`: sma, realized_vol y el umbral de
   // entrada existen los tres.
   bool entrada = above_sma && low_vol;
   bool salida  = below_sma || high_vol;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
