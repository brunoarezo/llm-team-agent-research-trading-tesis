//+------------------------------------------------------------------+
//| VOLA_ndx_1h_baa95af1.mq5                                         |
//| Ruptura de volatilidad en el Nasdaq a 1h: tras comp_bars barras  |
//| con el ATR por debajo de una fraccion de su media larga, se      |
//| compra el quiebre del maximo de cierres; trailing de ATR y       |
//| plazo fijo de 60 barras.                                         |
//|                                                                  |
//| EL SQUEEZE Y EL CANAL SE LEEN DE LA BARRA ANTERIOR               |
//|   `squeeze_active.shift(1)` y `channel_high.shift(1)`: la        |
//|   compresion debe estar activa en la barra 2 (las barras         |
//|   2..1+comp_bars TODAS con `atr/atr_ma < squeeze_ratio`) y el    |
//|   maximo de CIERRES de esas mismas barras es el nivel a romper.  |
//|   La barra 1 no participa ni en uno ni en otro.                  |
//|                                                                  |
//| EL COCIENTE ES ATR SOBRE SU MEDIA DE squeeze_lb ATRs             |
//|   `atr_ma = atr.rolling(squeeze_lb).mean()`: media de medias.    |
//|   Cada ATR es media simple de atr_n True Ranges. Para la barra k |
//|   hacen falta ATRs en k..k+squeeze_lb-1, o sea TRs desde la      |
//|   barra 2 hasta la 1+comp_bars+squeeze_lb+atr_n-3.               |
//|                                                                  |
//| EL PLAZO DE 60 BARRAS ES FIJO en el fuente (`bars_held >= 60`),  |
//|   no es parametro. El trailing usa el ATR de la barra en curso   |
//|   y el maximo se actualiza antes de comprobarlo.                 |
//|                                                                  |
//| ENTRADAS FILTRADAS POR ESTADO (if/else): 0 conflictos.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN         = 8;                   // atr_n
input int      InpSqueezeLb    = 45;                  // squeeze_lb
input double   InpSqueezeRatio = 0.7101946606319849;  // squeeze_ratio
input int      InpCompBars     = 10;                  // comp_bars
input double   InpExitAtr      = 1.970376223327831;   // exit_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define PLAZO_FIJO 60

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double maximo = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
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

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrMediaSimple(const int desp, const int n, double &salida)
  {
   double tr[];
   if(!SerieTR(desp, n, tr)) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += tr[k];
   salida = s / n;
   return(true);
  }

//--- squeeze_active en la barra 2: las barras 2..1+comp_bars, todas con
//--- atr/atr_ma < squeeze_ratio. Falso si falta cualquier dato (NaN).
bool SqueezeActivoPrevio(void)
  {
   int n_atr = InpCompBars + InpSqueezeLb - 1;       // ATRs en las barras 2..
   int n_tr  = n_atr + InpAtrN - 1;                  // TRs necesarios
   double tr[];
   if(!SerieTR(2, n_tr, tr)) return(false);

   double atr[];
   ArrayResize(atr, n_atr);
   for(int m = 0; m < n_atr; m++)
     {
      int j = InpAtrN - 1 + m;
      double s = 0.0;
      for(int q = j - InpAtrN + 1; q <= j; q++) s += tr[q];
      atr[m] = s / InpAtrN;
     }

   //--- Las ultimas comp_bars posiciones son las barras 1+comp_bars..2.
   for(int m = n_atr - InpCompBars; m < n_atr; m++)
     {
      double s = 0.0;
      for(int q = m - InpSqueezeLb + 1; q <= m; q++) s += atr[q];
      double atr_ma = s / InpSqueezeLb;
      //--- atr_ma == 0: cociente inf o NaN, nunca < ratio.
      if(!(atr_ma > 0.0 && atr[m] / atr_ma < InpSqueezeRatio))
         return(false);
     }
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal = 0.0, atr1 = 0.0;
   bool hay_canal = MaxCierres(2, InpCompBars, canal);
   bool hay_atr1  = AtrMediaSimple(1, InpAtrN, atr1);

   bool cruda = hay_canal && (c1 > canal) && SqueezeActivoPrevio();

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda)
        { entrada = true; dentro = true; barras = 0; maximo = c1; }
     }
   else
     {
      barras++;
      if(c1 > maximo) maximo = c1;
      bool trailing = hay_atr1 && (c1 < maximo - InpExitAtr * atr1);
      bool plazo    = (barras >= PLAZO_FIJO);
      if(trailing || plazo)
        { salida = true; dentro = false; barras = 0; maximo = 0.0; }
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
