//+------------------------------------------------------------------+
//| MOME_xauusd_4h_a0c387ab.mq5                                      |
//| Continuacion tras contraccion de rango en el oro en 4h: el ATR   |
//| corto esta por debajo de su cuantil historico, el cierre rompe   |
//| el maximo de las comp_n barras previas y esta sobre la SMA de    |
//| tendencia. Sale bajo la SMA corta o por plazo.                   |
//|                                                                  |
//| EL UMBRAL DE COMPRESION ES UN CUANTIL MOVIL DE 250 BARRAS        |
//|   `atr_comp.rolling(250).quantile(comp_pct/100)`: el 250 esta    |
//|   fijo en el fuente, min_periods=250, interpolacion lineal de    |
//|   pandas (pos = q*(n-1) sobre la ventana ordenada). Cada barra   |
//|   recalcula los 250 ATR de comp_n barras: 250 + comp_n - 1 TR.   |
//|                                                                  |
//| EL PRIMER TRUE RANGE DE LA HISTORIA ES HIGH - LOW                |
//|   pandas no tiene cierre previo en la barra 0 y el max(axis=1)   |
//|   ignora el NaN. Como el cuantil es la ventana mas larga (255    |
//|   barras contra 126 de la SMA), ese TR entra en la primera       |
//|   ventana valida: se replica con Bars() en vez de exigir un      |
//|   cierre previo que en esa barra no existe.                      |
//|                                                                  |
//| EL MAXIMO PREVIO EXCLUYE LA BARRA ACTUAL                         |
//|   `high.shift(1).rolling(comp_n).max()`: maximos 2..comp_n+1.    |
//|                                                                  |
//| if/else: la barra de entrada no sale. Conflictos segun el .md: 0.|
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCompN   = 6;                  // comp_n
input int      InpTendN   = 126;                // tend_n
input int      InpSalN    = 9;                  // sal_n
input int      InpHoldMax = 66;                 // hold_max
input double   InpCompPct = 36.35849722818159;  // comp_pct
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

//--- Fijo en el fuente, no es un parametro.
#define CUANTIL_N 250

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- True range de las `n` barras que terminan en `desp`, en orden
//--- cronologico (tr[0] la mas vieja). La primera barra de la historia
//--- no tiene cierre previo y vale high - low, como en pandas.
bool RangosVerdaderos(const int desp, const int n, double &tr[])
  {
   int primera = Bars(_Symbol, _Period) - 1;       // indice de la mas vieja
   if(desp + n - 1 > primera) return(false);
   bool hay_previo = (desp + n <= primera);
   int total = hay_previo ? n + 1 : n;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   ArrayResize(tr, n);
   int off = total - n;                            // 1 si hay cierre previo
   for(int k = 0; k < n; k++)
     {
      int i = k + off;
      double rango = h[i] - l[i];
      if(i == 0) { tr[k] = rango; continue; }
      double p = c[i - 1];
      tr[k] = MathMax(rango, MathMax(MathAbs(h[i] - p), MathAbs(l[i] - p)));
     }
   return(true);
  }

//--- Cuantil con la interpolacion lineal de pandas sobre `v` (se ordena).
double CuantilLineal(double &v[], const double q)
  {
   int n = ArraySize(v);
   ArraySort(v);
   double pos = q * (n - 1);
   int bajo = (int)MathFloor(pos);
   if(bajo >= n - 1) return(v[n - 1]);
   return(v[bajo] + (pos - bajo) * (v[bajo + 1] - v[bajo]));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   //--- ATR corto de las 250 barras que terminan en la 1, y su cuantil.
   bool   hay_comp = false;
   double atr_comp = 0.0, umbral = 0.0;
   int ntr = CUANTIL_N + InpCompN - 1;
   double tr[];
   if(RangosVerdaderos(1, ntr, tr))
     {
      double atrs[];
      ArrayResize(atrs, CUANTIL_N);
      for(int j = 0; j < CUANTIL_N; j++)
        {
         int fin = InpCompN - 1 + j;               // indice cronologico
         double s = 0.0;
         for(int k = fin - InpCompN + 1; k <= fin; k++) s += tr[k];
         atrs[j] = s / InpCompN;
        }
      atr_comp = atrs[CUANTIL_N - 1];
      umbral   = CuantilLineal(atrs, InpCompPct / 100.0);
      hay_comp = true;
     }

   //--- Maximo de las comp_n barras PREVIAS (shift(1)).
   double altos[];
   bool hay_max = (CopyHigh(_Symbol, _Period, 2, InpCompN, altos) == InpCompN);
   double prior_high = hay_max ? altos[ArrayMaximum(altos)] : 0.0;

   double tend_ma = 0.0, sal_ma = 0.0;
   bool hay_tend = Media(1, InpTendN, tend_ma);
   bool hay_sal  = Media(1, InpSalN, sal_ma);

   //--- Mascaras crudas; NaN de pandas = false.
   bool compression = hay_comp && atr_comp < umbral;
   bool breakout    = hay_max && cierre > prior_high;
   bool trend_ok    = hay_tend && cierre > tend_ma;
   bool raw_entry   = compression && breakout && trend_ok;
   bool raw_exit    = hay_sal && cierre < sal_ma;

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(raw_entry)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      if(raw_exit || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }

   //--- Conflicto: 0 barras segun el .md. Guarda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
