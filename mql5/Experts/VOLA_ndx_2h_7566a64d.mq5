//+------------------------------------------------------------------+
//| VOLA_ndx_2h_7566a64d.mq5                                         |
//| Compra del ndx 2h tras compresion del rango verdadero relativo   |
//| (ATR corto sobre ATR largo) con el cierre sobre la media de      |
//| tendencia; salida cuando el ratio se normaliza o por plazo.      |
//|                                                                  |
//| LOS DOS ATR SON MEDIA SIMPLE DEL TRUE RANGE                      |
//|   `tr.rolling(periodo).mean()`, no Wilder y no iATR. Las dos     |
//|   ventanas INCLUYEN la barra que decide, asi que el ratio se     |
//|   evalua sobre la barra 1.                                       |
//|                                                                  |
//| LOS DOS UMBRALES DEL RATIO NO SON SIMETRICOS                     |
//|   Entra con `ratio < umbral_comp` (0,812) y sale con             |
//|   `ratio > 1.0`: el 1,0 esta escrito en el fuente y no es        |
//|   parametro. Entre 0,812 y 1,0 no pasa nada.                     |
//|                                                                  |
//| UN ATR LARGO CERO DA RATIO INFINITO, NO VACIO                    |
//|   En pandas solo `0/0` es NaN. Se replica con un centinela       |
//|   enorme para que la salida por normalizacion se emita igual.    |
//|                                                                  |
//| LA SALIDA NO SE EVALUA EN LA BARRA DE ENTRADA                    |
//|   if/else sobre `en_posicion`; el contador arranca en 0, sube    |
//|   ANTES de la comprobacion y sale con `>=` (hold_max=25).        |
//|   0 conflictos. La ultima operacion queda abierta al final: 516  |
//|   entradas y 515 salidas.                                        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrCorto   = 10;                 // atr_corto
input int      InpAtrLargo   = 45;                 // atr_largo
input double   InpUmbralComp = 0.81242591695861;   // umbral_comp
input int      InpNTendencia = 136;                // n_tendencia
input int      InpHoldMax    = 25;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Media SIMPLE del True Range de `n` barras terminando en `desp`.
bool AtrMedia(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double s = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      s += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double atr_c = 0.0, atr_l = 0.0, media = 0.0;
   bool hay_c     = AtrMedia(1, InpAtrCorto, atr_c);
   bool hay_l     = AtrMedia(1, InpAtrLargo, atr_l);
   bool hay_media = Media(1, InpNTendencia, media);

   //--- ratio = atr_corto / atr_largo. Ver la cabecera para el caso cero.
   bool   hay_ratio = false;
   double ratio     = 0.0;
   if(hay_c && hay_l)
     {
      if(atr_l != 0.0)      { ratio = atr_c / atr_l; hay_ratio = true; }
      else if(atr_c != 0.0) { ratio = DBL_MAX;       hay_ratio = true; }
     }

   bool compresion  = hay_ratio && (ratio < InpUmbralComp);
   bool sobre_media = hay_media && (c1 > media);
   bool cruda       = compresion && sobre_media;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      bool normalizado = hay_ratio && (ratio > 1.0);
      if(normalizado || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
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
