//+------------------------------------------------------------------+
//| CARR_audjpy_1h_6744ce48.mq5                                      |
//| Carry del aussie-yen 1h por compresion de la volatilidad         |
//| realizada: compra cuando la desviacion de los log-retornos de 34 |
//| barras lleva dos barras por debajo de su propio cuantil bajo y   |
//| el precio esta sobre la media de 55; suelta al superar la        |
//| mediana de esa misma distribucion, al perder la media o a las 22 |
//| barras.                                                          |
//|                                                                  |
//| LA VOLATILIDAD ES UNA DESVIACION MUESTRAL, ddof = 1              |
//|   `np.log(close/close.shift(1)).rolling(34).std()`: pandas usa   |
//|   ddof=1 por defecto, o sea divisor 33. El port la calcula en    |
//|   dos pasadas (media y suma de cuadrados de las desviaciones)    |
//|   para no perder digitos con retornos del orden de 1e-4.         |
//|                                                                  |
//| LA VENTANA LARGA ES rv_lookback * 5, NO UN PARAMETRO             |
//|   `long_window = 34 * 5 = 170`, y sobre ella salen el cuantil    |
//|   comp_pct y la mediana. `rolling(170)` sin min_periods exige    |
//|   las 170 observaciones completas, asi que hacen falta 205       |
//|   cierres: 170 + 34 para la primera rv + 1 para el primer        |
//|   log-retorno. El cuantil es el de numpy con interpolacion       |
//|   lineal: posicion q*(n-1) entre los dos vecinos ordenados.      |
//|                                                                  |
//| LA COMPRESION SE MIDE EN DOS BARRAS SEGUIDAS                     |
//|   `compressed_now & compressed_prev`, y cada una compara SU rv   |
//|   con SU umbral (los dos desplazados con shift(1)). De ahi que   |
//|   el port calcule el cuantil dos veces, sobre dos ventanas de    |
//|   170 corridas una barra. La mediana de la salida sale de la     |
//|   misma ventana ordenada que el umbral de la barra actual.       |
//|                                                                  |
//| EL ESTADO SE CALIENTA sobre la historia anterior al arranque     |
//|   desplazado del tester, acotada a InpDesde y sin operar.        |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpRvLookback = 34;                   // rv_lookback
input double   InpCompPct    = 0.15111589946599066;  // comp_pct
input int      InpTrendN     = 55;                   // trend_n
input int      InpHoldBars   = 22;                   // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_dentro   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Cuantil de numpy sobre un array YA ordenado, interpolacion lineal.
double CuantilOrdenado(const double &v[], const int n, const double q)
  {
   if(n <= 0) return(0.0);
   if(n == 1) return(v[0]);
   double pos = q * (n - 1);
   int lo = (int)MathFloor(pos);
   if(lo >= n - 1) return(v[n - 1]);
   double frac = pos - lo;
   return(v[lo] + frac * (v[lo + 1] - v[lo]));
  }

//+------------------------------------------------------------------+
//| Calcula, en el desplazamiento `desp`: rv, rv de la barra previa, |
//| los dos umbrales por cuantil, la mediana y la media de cierres.  |
//+------------------------------------------------------------------+
bool Estadisticos(const int desp, double &rv_now, double &rv_prev,
                  double &thr_now, double &thr_prev, double &mediana,
                  double &sma, double &cierre)
  {
   int L = InpRvLookback;
   int W = 5 * L;
   int M = W + L + 1;
   if(InpTrendN > M) M = InpTrendN;

   double c[];
   if(CopyClose(_Symbol, _Period, desp, M, c) != M) return(false);
   cierre = c[M - 1];
   if(cierre <= 0.0) return(false);

   //--- log-retornos: lr[a] = log(c[a]/c[a-1]), a = 1..M-1
   double lr[];
   ArrayResize(lr, M);
   lr[0] = 0.0;
   for(int a = 1; a < M; a++)
     {
      if(c[a] <= 0.0 || c[a - 1] <= 0.0) return(false);
      lr[a] = MathLog(c[a] / c[a - 1]);
     }

   //--- rv[a] = std muestral de lr[a-L+1..a], para a = L .. M-1
   int nrv = M - L;                       // W + 1 valores
   double rvv[];
   ArrayResize(rvv, nrv);
   for(int j = 0; j < nrv; j++)
     {
      int a = L + j;
      double suma = 0.0;
      for(int k = a - L + 1; k <= a; k++) suma += lr[k];
      double media = suma / L;
      double acum = 0.0;
      for(int k = a - L + 1; k <= a; k++)
        {
         double d = lr[k] - media;
         acum += d * d;
        }
      rvv[j] = MathSqrt(acum / (L - 1));
     }

   rv_now  = rvv[nrv - 1];
   rv_prev = rvv[nrv - 2];

   //--- Ventana de la barra actual: rvv[1..W]. Da umbral y mediana.
   double va[], vb[];
   ArrayResize(va, W);
   ArrayResize(vb, W);
   for(int k = 0; k < W; k++)
     {
      va[k] = rvv[k + 1];   // termina en la barra actual
      vb[k] = rvv[k];       // termina en la barra previa
     }
   ArraySort(va);
   ArraySort(vb);
   thr_now  = CuantilOrdenado(va, W, InpCompPct);
   mediana  = CuantilOrdenado(va, W, 0.5);
   thr_prev = CuantilOrdenado(vb, W, InpCompPct);

   //--- Media simple de los TrendN cierres que terminan en la barra actual.
   double s = 0.0;
   for(int k = M - InpTrendN; k < M; k++) s += c[k];
   sma = s / InpTrendN;
   return(true);
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double rv_now, rv_prev, thr_now, thr_prev, mediana, sma, cierre;
   if(!Estadisticos(desp, rv_now, rv_prev, thr_now, thr_prev, mediana, sma, cierre))
      return(false);

   bool comprimida_ahora = (rv_now < thr_now);
   bool comprimida_antes = (rv_prev < thr_prev);
   bool sobre_tendencia  = (cierre > sma);

   bool cruda        = comprimida_ahora && comprimida_antes && sobre_tendencia;
   bool ruptura_vol  = (rv_now > mediana);
   bool ruptura_tend = (cierre < sma);

   if(g_dentro)
     {
      g_barras++;
      if(g_barras >= InpHoldBars || ruptura_vol || ruptura_tend)
        {
         salida = true;
         g_dentro = false;
         g_barras = 0;
        }
     }
   else
     {
      if(cruda)
        {
         entrada = true;
         g_dentro = true;
         g_barras = 0;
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
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CARR_6744ce48: calentamiento sobre ", repasadas, " barras previas");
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
   if(!EvaluarBarra(1, entrada, salida))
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
