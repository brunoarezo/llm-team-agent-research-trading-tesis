//+------------------------------------------------------------------+
//| VOLA_sp500_1h_25aefcc6.mq5                                       |
//| Port de "Prima de volatilidad en el S&P 500: compra tras salto   |
//| de volatilidad realizada con cierre debil y salida por           |
//| normalizacion".                                                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| `entries` SE DEVUELVE CRUDA                                       |
//|   Medido: 4.915 entradas crudas contra 1.035 salidas. La maquina |
//|   de estados solo construye `exits`, asi que quien ve el motor   |
//|   es la mascara cruda y no el estado. En las barras que traen    |
//|   las dos, el motor descarta ambas y MANTIENE la posicion,       |
//|   mientras la maquina ya se dio por fuera: los dos estados se    |
//|   separan ahi a proposito.                                        |
//|                                                                  |
//| RETORNOS LOGARITMICOS Y DESVIACION MUESTRAL                       |
//|   `np.log(close/close.shift(1))` con `.std()` de ddof=1.          |
//|                                                                  |
//| min_periods IGUALA LA VENTANA DEL CUANTIL                         |
//|   `rolling(184, min_periods=184)`: o estan las 184 volatilidades |
//|   o el umbral es NaN. La ventana NO se encoge al principio.       |
//|                                                                  |
//|   184 es PAR, asi que la mediana promedia los dos centrales.     |
//|                                                                  |
//| LA POSICION DEL CIERRE CON RANGO CERO VALE 0,5                    |
//|   `bar_range.replace(0, nan)` y luego `fillna(0.5)`. Una barra   |
//|   plana queda en el medio, y con un umbral de 0,363 eso la       |
//|   descarta: la estrategia quiere el cierre en la parte BAJA.      |
//|                                                                  |
//| LA SALIDA TEMPRANA ES QUE LA VOLATILIDAD VUELVA BAJO SU MEDIANA  |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpRvWindow      = 14;                   // ventana de la volatilidad (rv_window)
input int      InpRvLookback    = 184;                  // ventana de umbral y mediana (rv_lookback)
input double   InpRvPercentile  = 0.7282277857638597;   // cuantil de entrada (rv_percentile)
input double   InpClosePosThres = 0.36275278983935083;  // posicion maxima del cierre (close_pos_thresh)
input int      InpHoldMax       = 21;                   // plazo maximo (hold_max)
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

CTesisArnes arnes;

bool siguiendo     = false;
int  barras_dentro = 0;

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

//+------------------------------------------------------------------+
bool VolatilidadYUmbrales(double &rv_actual, double &umbral, double &mediana)
  {
   int M = InpRvLookback + InpRvWindow + 1;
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

   double rv[];
   ArrayResize(rv, M);
   for(int k = 0; k < M; k++) rv[k] = 0.0;
   for(int k = InpRvWindow; k < M; k++)
     {
      double m = 0.0;
      for(int j = k - InpRvWindow + 1; j <= k; j++) m += lr[j];
      m /= InpRvWindow;
      double s2 = 0.0;
      for(int j = k - InpRvWindow + 1; j <= k; j++)
        {
         double d = lr[j] - m;
         s2 += d * d;
        }
      rv[k] = MathSqrt(s2 / (InpRvWindow - 1));
     }
   rv_actual = rv[M - 1];

   int desde = M - InpRvLookback;
   if(desde < InpRvWindow) return(false);      // min_periods = ventana entera

   double muestra[];
   ArrayResize(muestra, InpRvLookback);
   for(int k = desde; k < M; k++)
      muestra[k - desde] = rv[k];

   ArraySort(muestra);
   umbral  = CuantilLineal(muestra, InpRvLookback, InpRvPercentile);
   mediana = MedianaDe(muestra, InpRvLookback);
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   if(cierre == 0.0 || alto == 0.0 || bajo == 0.0)
      return;

   double rv, umbral, mediana;
   bool valido = VolatilidadYUmbrales(rv, umbral, mediana);

   double rango = alto - bajo;
   double pos_cierre = (rango == 0.0) ? 0.5 : (cierre - bajo) / rango;

   // `entries` cruda: no depende del estado.
   bool entrada_cruda = valido && rv > umbral && pos_cierre < InpClosePosThres;

   bool salida = false;
   if(siguiendo)
     {
      barras_dentro++;
      bool normalizada = valido && rv < mediana;
      if(normalizada || barras_dentro >= InpHoldMax)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }
   else
     {
      if(entrada_cruda)
        {
         siguiendo = true;
         barras_dentro = 0;
        }
     }

   if(entrada_cruda && salida)
      return;                       // el motor descarta la barra entera

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada_cruda)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
