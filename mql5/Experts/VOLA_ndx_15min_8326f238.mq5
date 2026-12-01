//+------------------------------------------------------------------+
//| VOLA_ndx_15min_8326f238.mq5                                      |
//| Compra de la contraccion extrema de rango en el Nasdaq a 15 min: |
//| min_barras velas seguidas con True Range por debajo de una       |
//| fraccion del rango medio, cerrando sobre la media.               |
//|                                                                  |
//| LA COMPRESION SE CUENTA BARRA A BARRA CON SU PROPIO RANGO MEDIO  |
//|   `comprimido = tr < k * tr.rolling(n_rango).mean()` en cada     |
//|   barra, y `consecutivas = comprimido.rolling(min_barras).sum()`.|
//|   Cada una de las min_barras barras se compara con el rango      |
//|   medio que TERMINA en ella, no con el de la barra 1.            |
//|                                                                  |
//| EL OBJETIVO Y EL RANGO SE CONGELAN EN LA ENTRADA                 |
//|   `entry_rango_medio` se guarda al entrar y el objetivo es       |
//|   `k * entry_rango_medio * 3` desde `entry_price` (el cierre de  |
//|   la barra de senal). La salida por expansion, en cambio, usa    |
//|   el TR y el rango medio de la barra en curso:                   |
//|   `tr > 2 * rango_medio & close < (high + low) / 2`.             |
//|                                                                  |
//| EL TRUE RANGE DE LA PRIMERA BARRA DE LA SERIE ES H-L             |
//|   `pd.concat(...).max(axis=1)` ignora el NaN del cierre previo.  |
//|   Como n_ma=25 y n_rango+min_barras-1=25 calientan a la vez, se  |
//|   respeta para que la primera barra posible coincida.            |
//|                                                                  |
//| ENTRADAS FILTRADAS POR ESTADO (if/else): 0 conflictos. El plazo  |
//| se incrementa antes de comprobar y sale con `>=`.                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNRango      = 21;                  // n_rango
input double   InpKCompresion = 0.6768825749755116;  // k_compresion
input int      InpMinBarras   = 5;                   // min_barras
input int      InpNMa         = 25;                  // n_ma
input int      InpHoldBars    = 26;                  // hold_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double precio_entrada = 0.0;
double rango_entrada  = 0.0;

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

//--- True Range de `n` barras terminando en `desp`, en orden cronologico.
//--- La primera barra de la serie no tiene cierre previo y vale H-L.
bool SerieTR(const int desp, const int n, double &tr[])
  {
   int total = Bars(_Symbol, _Period);
   if(n <= 0 || desp + n > total) return(false);
   bool hay_previo = (desp + n < total);
   int cnt = hay_previo ? n + 1 : n;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, cnt, h) != cnt) return(false);
   if(CopyLow(_Symbol,   _Period, desp, cnt, l) != cnt) return(false);
   if(CopyClose(_Symbol, _Period, desp, cnt, c) != cnt) return(false);
   ArrayResize(tr, n);
   int off = hay_previo ? 1 : 0;
   for(int k = 0; k < n; k++)
     {
      int j = k + off;
      double rango = h[j] - l[j];
      if(j == 0) { tr[k] = rango; continue; }
      double p = c[j - 1];
      tr[k] = MathMax(rango, MathMax(MathAbs(h[j] - p), MathAbs(l[j] - p)));
     }
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   //--- TR y rango medio de la barra 1.
   double tr1 = 0.0, rango1 = 0.0;
   bool hay_tr1 = false, hay_rango1 = false;
     {
      double t[];
      if(SerieTR(1, 1, t)) { tr1 = t[0]; hay_tr1 = true; }
      if(SerieTR(1, InpNRango, t))
        {
         double s = 0.0;
         for(int k = 0; k < InpNRango; k++) s += t[k];
         rango1 = s / InpNRango;
         hay_rango1 = true;
        }
     }

   //--- Compresiones consecutivas: cada barra contra SU rango medio.
   int  consecutivas = 0;
   bool hay_consec = false;
     {
      int n_tr = InpMinBarras + InpNRango - 1;
      double t[];
      if(SerieTR(1, n_tr, t))
        {
         hay_consec = true;
         for(int m = 0; m < InpMinBarras; m++)
           {
            int j = InpNRango - 1 + m;
            double s = 0.0;
            for(int q = j - InpNRango + 1; q <= j; q++) s += t[q];
            double rm = s / InpNRango;
            if(t[j] < InpKCompresion * rm) consecutivas++;
           }
        }
      else if(hay_tr1)
        {
         //--- Hay menos de n_tr barras: `consecutivas` es NaN salvo que
         //--- todas las barras de la ventana tengan rango medio, cosa que
         //--- no ocurre. Sin senal.
         hay_consec = false;
        }
     }

   double sma = 0.0;
   bool hay_sma = Media(1, InpNMa, sma);

   bool senal = hay_rango1 && hay_sma && hay_consec
                && consecutivas >= InpMinBarras
                && c1 > sma;

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      double avance   = c1 - precio_entrada;
      double objetivo = InpKCompresion * rango_entrada * 3.0;
      bool cond_objetivo = (avance > objetivo);
      bool cond_tiempo   = (barras >= InpHoldBars);
      bool cond_expansion = false;
      if(hay_rango1 && hay_tr1)
        {
         double punto_medio = (h1 + l1) / 2.0;
         if(tr1 > 2.0 * rango1 && c1 < punto_medio)
            cond_expansion = true;
        }
      if(cond_objetivo || cond_tiempo || cond_expansion)
        { salida = true; dentro = false; barras = 0; }
     }
   else
     {
      if(senal)
        {
         entrada = true; dentro = true;
         precio_entrada = c1; rango_entrada = rango1; barras = 0;
        }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
