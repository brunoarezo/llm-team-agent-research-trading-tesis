//+------------------------------------------------------------------+
//| VOLA_ndx_2h_b909dc20.mq5                                         |
//| Compra tras doble cierre de expansion bajista bajo la banda      |
//| inferior en el Nasdaq; sale por media, por tiempo o por stop.    |
//|                                                                  |
//| LA ENTRADA LLEVA UN shift(1): SE DECIDE CON LA BARRA ANTERIOR    |
//|   `(double_expansion & below_band).shift(1)`. La senal de la     |
//|   barra i se calcula con las barras i-1 e i-2: la expansion      |
//|   bajista en las dos y el cierre de i-1 bajo la banda de i-1.    |
//|   El precio de entrada y el ATR del stop, en cambio, son los de  |
//|   la barra i, la que emite la senal.                             |
//|                                                                  |
//| ENTRADAS CRUDAS, SALIDAS DE LA MAQUINA DE ESTADOS                |
//|   `entries` se devuelve sin filtrar por posicion (228 entradas   |
//|   para 167 operaciones). La barra que sale hace `continue` y no  |
//|   reentra en la maquina interna, pero la senal cruda puede       |
//|   coincidir con una salida: 6 veces. En esas barras el motor no  |
//|   abre ni cierra, de ahi la guarda.                              |
//|                                                                  |
//| EL STOP ES 2 ATR FIJOS, NO ES PARAMETRO                          |
//|   `close < entry_price - 2.0 * entry_atr`, con el ATR de la      |
//|   barra de entrada. La desviacion de la banda es muestral        |
//|   (ddof=1) y el tope de barras es `i - entry_idx >= hold_max`.   |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 6.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN    = 26;                 // atr_n
input double   InpKRange  = 1.2918577687252804; // k_range
input int      InpMaN     = 45;                 // ma_n
input double   InpBandK   = 2.2442585582783083; // band_k
input int      InpHoldMax = 7;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro          = false;
int    barras_dentro   = 0;
double precio_entrada  = 0.0;
double atr_entrada     = 0.0;
bool   hay_atr_entrada = false;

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

//--- Media y desviacion MUESTRAL (ddof=1) de `n` cierres terminando en `desp`.
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   media = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (c[k] - media) * (c[k] - media);
   desv = MathSqrt(sc / (n - 1));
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

//--- Expansion bajista de la barra `desp`: cierre bajo apertura y rango
//--- mayor que k veces el ATR de esa barra. Sin ATR es falso, como NaN.
bool ExpansionBajista(const int desp)
  {
   double atr = 0.0;
   if(!AtrSimple(desp, InpAtrN, atr)) return(false);
   double o = iOpen(_Symbol, _Period, desp);
   double c = iClose(_Symbol, _Period, desp);
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   if(c <= 0.0 || o <= 0.0) return(false);
   return((c < o) && ((h - l) > InpKRange * atr));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0 || c2 <= 0.0)
      return;

   //--- Senal cruda, desplazada una barra: doble expansion en 2 y 3,
   //--- cierre de 2 bajo la banda calculada en 2.
   double media2 = 0.0, desv2 = 0.0;
   bool hay_banda = MediaYDesv(2, InpMaN, media2, desv2);
   bool entrada   = ExpansionBajista(2) && ExpansionBajista(3)
                    && hay_banda && (c2 < media2 - InpBandK * desv2);

   double ma1 = 0.0, atr1 = 0.0;
   bool hay_ma  = Media(1, InpMaN, ma1);
   bool hay_atr = AtrSimple(1, InpAtrN, atr1);

   bool salida = false;
   if(dentro)
     {
      barras_dentro++;                                   // i - entry_idx
      bool objetivo = hay_ma && (c1 > ma1);
      bool tiempo   = (barras_dentro >= InpHoldMax);
      bool stop     = hay_atr_entrada && (c1 < precio_entrada - 2.0 * atr_entrada);
      if(objetivo || tiempo || stop)
        {
         salida = true;
         dentro = false;
        }
     }

   //--- `continue` en el fuente: la barra que sale no reentra.
   if(!salida && !dentro && entrada)
     {
      dentro          = true;
      barras_dentro   = 0;
      precio_entrada  = c1;
      atr_entrada     = atr1;
      hay_atr_entrada = hay_atr;
     }

   //--- Conflicto: 6 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
