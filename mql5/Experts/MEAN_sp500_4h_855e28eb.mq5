//+------------------------------------------------------------------+
//| MEAN_sp500_4h_855e28eb.mq5                                       |
//| Reversion tras capitulacion de dos barras en el S&P 500 en 4h:   |
//| dos cierres a la baja, caida grande en ATR, cierre bajo la banda |
//| y tendencia larga intacta. Sale al recuperar la media de la      |
//| banda o por plazo.                                               |
//|                                                                  |
//| EL ATR ES DE 14 BARRAS, FIJO, Y VA DESPLAZADO DOS BARRAS         |
//|   `atr_prev = atr.shift(2)`: el ATR conocido ANTES de las dos    |
//|   barras de caida. En el port es la media simple de 14 TR que    |
//|   termina en el indice 3. El 14 no esta en PARAM_SPACE.          |
//|                                                                  |
//| LA BANDA USA ddof=0, AL REVES QUE CASI TODAS                     |
//|   `rolling(banda_n).std(ddof=0)`: desviacion poblacional de los  |
//|   CIERRES, no de retornos. Con ddof=1 la banda queda mas ancha   |
//|   y entra menos.                                                 |
//|                                                                  |
//| LA RECUPERACION ES `>=`, NO `>`                                  |
//|   `close >= sma_banda`. Un cierre exactamente en la media sale.  |
//|                                                                  |
//| LA BARRA DE SALIDA NO PUEDE ENTRAR                               |
//|   El `continue` del fuente salta la entrada en la barra que      |
//|   sale. Conflictos segun el .md: 0. Guarda por uniformidad.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpCaidaAtr = 0.9031767055900486;  // caida_atr
input int      InpBandaN   = 13;                  // banda_n
input double   InpBandaK   = 1.19702783732057;    // banda_k
input int      InpHoldMax  = 16;                  // hold_max
input int      InpSmaLargo = 219;                 // sma_largo
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

//--- Fijo en el fuente, no es un parametro.
#define ATR_N 14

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

//--- Media y desviacion ddof=0 de `n` cierres terminando en `desp`.
bool MediaYDesv0(const int desp, const int n, double &media, double &desv)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   media = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (c[k] - media) * (c[k] - media);
   desv = MathSqrt(sc / n);
   return(true);
  }

//--- ATR de media SIMPLE de `n` TR terminando en `desp`.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   double c3 = iClose(_Symbol, _Period, 3);
   if(c1 <= 0.0)
      return;

   double atr_prev = 0.0, sma_b = 0.0, std_b = 0.0, sma_l = 0.0;
   bool hay_atr   = AtrSimple(3, ATR_N, atr_prev);        // atr.shift(2)
   bool hay_banda = MediaYDesv0(1, InpBandaN, sma_b, std_b);
   bool hay_largo = Media(1, InpSmaLargo, sma_l);

   //--- Mascaras crudas; NaN de pandas = false.
   bool two_down   = (c2 > 0.0 && c3 > 0.0) && c1 < c2 && c2 < c3;
   bool big_drop   = hay_atr && (c3 > 0.0) && (c1 - c3) < (-InpCaidaAtr * atr_prev);
   bool below_band = hay_banda && c1 < (sma_b - InpBandaK * std_b);
   bool above_str  = hay_largo && c1 > sma_l;
   bool raw_entry  = two_down && big_drop && below_band && above_str;

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      bool recovered = hay_banda && c1 >= sma_b;
      bool timed_out = barras >= InpHoldMax;
      if(recovered || timed_out)
        { salida = true; dentro = false; barras = 0; }
     }
   else if(raw_entry)
     { entrada = true; dentro = true; barras = 0; }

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
