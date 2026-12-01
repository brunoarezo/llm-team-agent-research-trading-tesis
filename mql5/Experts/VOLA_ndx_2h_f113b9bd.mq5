//+------------------------------------------------------------------+
//| VOLA_ndx_2h_f113b9bd.mq5                                         |
//| Ruptura de compresion de volatilidad al alza en el Nasdaq con    |
//| confirmacion de rango verdadero.                                 |
//|                                                                  |
//| EL UMBRAL ES UN CUANTIL MOVIL DE 200 BARRAS                      |
//|   `hist_range.rolling(200).quantile(squeeze_q)`, con la          |
//|   interpolacion lineal de pandas: la posicion es q*(n-1) y el    |
//|   valor sale de interpolar entre los dos vecinos. Coger el       |
//|   elemento `int(q*n)` daria otro numero casi siempre.            |
//|                                                                  |
//|   200 no es un parametro: esta fijo. Y la ventana es COMPLETA,   |
//|   sin min_periods, asi que no hay valor hasta la barra 200.      |
//|                                                                  |
//| LA SALIDA POR PLAZO ES UN DESPLAZAMIENTO DE LAS ENTRADAS         |
//|   `entries.shift(hold_bars)`: cada SENAL produce una salida 32   |
//|   barras despues, haya abierto o no. Por eso va en una cola.     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: EL MOTOR NO HACE NADA        |
//|   Ocurre en 4 barras. `from_signals` se llama sin               |
//|   `conflict_mode` y ahi no abre ni cierra.                       |
//|                                                                  |
//| EL PUNTO MEDIO SE ARRASTRA desde la ultima entrada.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSqueezeN  = 26;                  // squeeze_n
input double   InpSqueezeQ  = 0.32935952572265587; // squeeze_q
input double   InpRangeMult = 1.501838583614842;   // range_mult
input int      InpHoldBars  = 32;                  // hold_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define VENTANA_CUANTIL 200
#define ATR_FIJO 14

CTesisArnes arnes;

double g_rangos[];
int    g_nr = 0;

bool   g_cola[];
int    g_pos = 0;

double g_medio = 0.0;
bool   g_hay_medio = false;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   ArrayResize(g_cola, InpHoldBars);
   ArrayInitialize(g_cola, false);
   return(INIT_SUCCEEDED);
  }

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

//--- Rango verdadero de la barra `desp`.
bool RangoVerdadero(const int desp, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   double p = iClose(_Symbol, _Period, desp + 1);
   if(h <= 0.0 || p <= 0.0) return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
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

//--- Empuja `v` en un buffer circular de tamano `maximo`.
void Empujar(double &buf[], int &n, const int maximo, const double v)
  {
   if(n < maximo)
     {
      ArrayResize(buf, n + 1);
      buf[n] = v; n++;
      return;
     }
   for(int k = 1; k < n; k++) buf[k - 1] = buf[k];
   buf[n - 1] = v;
  }

//--- Mediana de un buffer, sin alterarlo.
double MedianaDe(const double &buf[], const int n)
  {
   double v[];
   ArrayResize(v, n);
   ArrayCopy(v, buf, 0, 0, n);
   ArraySort(v);
   int m = n / 2;
   return((n % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]));
  }

//--- Cuantil con la interpolacion lineal de pandas.
double CuantilDe(const double &buf[], const int n, const double q)
  {
   double v[];
   ArrayResize(v, n);
   ArrayCopy(v, buf, 0, 0, n);
   ArraySort(v);
   double pos = q * (n - 1);
   int lo = (int)MathFloor(pos);
   int hi = (int)MathCeil(pos);
   return(v[lo] + (v[hi] - v[lo]) * (pos - lo));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double altos[], bajos[];
   bool hay_rango = (CopyHigh(_Symbol, _Period, 2, InpSqueezeN, altos) == InpSqueezeN)
                    && (CopyLow(_Symbol, _Period, 2, InpSqueezeN, bajos) == InpSqueezeN);
   double hi = 0.0, lo = 0.0, rango = 0.0;
   if(hay_rango)
     {
      hi = altos[ArrayMaximum(altos)];
      lo = bajos[ArrayMinimum(bajos)];
      rango = hi - lo;
      Empujar(g_rangos, g_nr, VENTANA_CUANTIL, rango);
     }

   double tr = 0.0, atr = 0.0;
   bool hay_tr  = RangoVerdadero(1, tr);
   bool hay_atr = AtrSimple(1, ATR_FIJO, atr);

   bool entrada = false;
   if(hay_rango && g_nr >= VENTANA_CUANTIL && hay_tr && hay_atr)
     {
      double umbral = CuantilDe(g_rangos, g_nr, InpSqueezeQ);
      if(rango <= umbral && cierre > hi && tr > InpRangeMult * atr)
        {
         entrada = true;
         g_medio = (hi + lo) / 2.0;
         g_hay_medio = true;
        }
     }

   //--- La salida por plazo es la senal de hold_bars barras atras.
   bool por_plazo = g_cola[g_pos];
   g_cola[g_pos] = entrada;
   g_pos = (g_pos + 1) % InpHoldBars;

   bool por_medio = g_hay_medio && (cierre < g_medio);
   bool salida = por_plazo || por_medio;

   //--- Conflicto: el motor ignora las dos senales. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
