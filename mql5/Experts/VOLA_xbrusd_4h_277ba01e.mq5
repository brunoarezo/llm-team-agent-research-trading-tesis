//+------------------------------------------------------------------+
//| VOLA_xbrusd_4h_277ba01e.mq5                                      |
//| Compra de la contraccion extrema de rango en el Brent, con       |
//| salida por expansion, plazo o stop.                              |
//|                                                                  |
//| TRES SALIDAS, Y NINGUNA DEPENDE DE LA POSICION                   |
//|   Expansion, plazo y stop se calculan vectorialmente y se unen   |
//|   con un OR. Se emiten aunque no haya nada abierto; el motor las |
//|   ignora y el arnes tambien.                                     |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA ULTIMA SENAL                            |
//|   `entries.groupby(entries.cumsum()).cumcount()`: el contador se |
//|   reinicia en cada senal de entrada, y la propia barra de        |
//|   entrada vale 0.                                                |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: EL MOTOR NO HACE NADA        |
//|   Ocurre UNA vez en 195 operaciones, el 2022-10-31 04:00. Sin la |
//|   guarda el port cierra ahi y sale dos barras antes que Python:   |
//|   99,49% de salidas coincidentes en vez del 100%. Una sola barra  |
//|   de 12.244, y basta para no pasar al 100%.                       |
//|                                                                  |
//| EL STOP ES EL MINIMO PREVIO A LA ENTRADA, ARRASTRADO             |
//|   `pre_bar_low.where(entries).ffill()`: se fija en la barra de   |
//|   entrada con el minimo de las `short_atr` barras ANTERIORES, y  |
//|   sigue vigente hasta la siguiente entrada aunque ya se haya     |
//|   cerrado la posicion.                                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpShortAtr = 14;                 // short_atr
input int      InpLongAtr  = 30;                 // long_atr
input double   InpCompRatio = 0.8500125768834009; // comp_ratio
input int      InpTrendN   = 37;                 // trend_n
input int      InpHoldMax  = 34;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

double g_stop = 0.0;
bool   g_hay_stop = false;
int    g_desde = -1;
bool   g_hubo = false;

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

   double corto = 0.0, largo = 0.0, tend = 0.0;
   bool hay_corto = AtrSimple(1, InpShortAtr, corto);
   bool hay_largo = AtrSimple(1, InpLongAtr, largo);
   bool hay_tend  = Media(1, InpTrendN, tend);

   bool entrada = hay_corto && hay_largo && hay_tend
                  && corto < InpCompRatio * largo && cierre > tend;

   if(entrada)
     {
      double bajos[];
      if(CopyLow(_Symbol, _Period, 2, InpShortAtr, bajos) == InpShortAtr)
        { g_stop = bajos[ArrayMinimum(bajos)]; g_hay_stop = true; }
      g_desde = 0; g_hubo = true;
     }
   else if(g_hubo)
      g_desde++;

   bool expansion = hay_corto && hay_largo && (corto > largo);
   bool plazo = g_hubo && (g_desde >= InpHoldMax);
   bool golpe = g_hay_stop && (cierre < g_stop);
   bool salida = expansion || plazo || golpe;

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
