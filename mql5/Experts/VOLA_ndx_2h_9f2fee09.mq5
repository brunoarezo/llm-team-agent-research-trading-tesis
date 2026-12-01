//+------------------------------------------------------------------+
//| VOLA_ndx_2h_9f2fee09.mq5                                         |
//| Venta de prima de volatilidad en el Nasdaq: compra tras una      |
//| contraccion de rango, con la tendencia a favor.                  |
//|                                                                  |
//| LA MEDIANA DEL ATR TIENE VENTANA PARCIAL                         |
//|   `atr.rolling(250, min_periods=max(atr_n, 30)).median()`. La    |
//|   ventana es de 250 barras pero empieza a dar valor con 30, y    |
//|   durante 220 barras la mediana se calcula sobre MENOS de 250.   |
//|                                                                  |
//|   Exigir las 250 completas retrasaria la primera senal casi un   |
//|   mes de reloj; usar siempre 30 daria otro numero. Por eso el    |
//|   buffer crece hasta 250 y la mediana se toma sobre lo que haya. |
//|                                                                  |
//| 250 NO ES UN PARAMETRO: esta fijo en el fuente.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN     = 9;                  // atr_n
input double   InpQUmbral  = 0.6274131772841764; // q_umbral
input int      InpTrendN   = 36;                 // trend_n
input int      InpHoldBars = 9;                  // hold_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define VENTANA_MEDIANA 250

CTesisArnes arnes;

double g_atr[];
int    g_natr = 0;

bool dentro = false;
int  barras = 0;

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

   double atr = 0.0, tend = 0.0;
   bool hay_atr  = AtrSimple(1, InpAtrN, atr);
   bool hay_tend = Media(1, InpTrendN, tend);

   if(hay_atr)
      Empujar(g_atr, g_natr, VENTANA_MEDIANA, atr);

   int minimo = (int)MathMax(InpAtrN, 30);
   bool hay_med = (g_natr >= minimo);
   double mediana = hay_med ? MedianaDe(g_atr, g_natr) : 0.0;

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      bool roto = hay_tend && (cierre < tend);
      if(barras >= InpHoldBars || roto)
        { salida = true; dentro = false; barras = 0; }
     }
   else
     {
      if(hay_atr && hay_med && hay_tend
         && atr < InpQUmbral * mediana && cierre > tend)
        { entrada = true; dentro = true; barras = 0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
