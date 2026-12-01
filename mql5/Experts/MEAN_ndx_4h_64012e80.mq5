//+------------------------------------------------------------------+
//| MEAN_ndx_4h_64012e80.mq5                                         |
//| Compra del retroceso del Nasdaq contra la banda inferior con la  |
//| tendencia larga intacta, confirmada por una vela alcista.        |
//|                                                                  |
//| EL STOP SE ANCLA AL RANGO DE LA BARRA DE ENTRADA                 |
//|   `stop = low - stop_mult * (high - low)` de la barra que abre.  |
//|   No es un ATR: es el rango de UNA barra, la de la entrada, y no |
//|   se recalcula despues.                                          |
//|                                                                  |
//| LA CONFIRMACION ES `close > open`, NO UN INDICADOR               |
//|   Exige que la propia vela de entrada sea alcista. Es facil      |
//|   pasarla por alto porque no aparece en `indicators()`.          |
//|                                                                  |
//| LA BANDA USA LA DESVIACION DE LOS RETORNOS, escalada por la      |
//| media —como la de eurgbp y al reves que la de ndx 2h—.           |
//|                                                                  |
//| DOS VENTANAS: 166 para la tendencia y 41 para la banda.          |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: el fuente usa if/else.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaN      = 166;                // ma_n
input int      InpBandaN   = 41;                 // banda_n
input double   InpKSd      = 1.529674791388448;  // k_sd
input int      InpHoldMax  = 5;                  // hold_max
input double   InpStopMult = 0.814033578633614;  // stop_mult
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double stop   = 0.0;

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

//--- Desviacion ddof=1 de los RETORNOS de `n` barras terminando en `desp`.
//--- Hacen falta n+1 cierres: el primer retorno de pandas es NaN.
bool DesvRetornos(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0) return(false);
      r[k - 1] = c[k] / c[k - 1] - 1.0;
     }
   double s = 0.0;
   for(int k = 0; k < n; k++) s += r[k];
   double m = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - m) * (r[k] - m);
   salida = MathSqrt(sc / (n - 1));
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double abre   = iOpen(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double tendencia = 0.0, banda_media = 0.0, bv = 0.0;
   bool hay_tend  = Media(1, InpMaN, tendencia);
   bool hay_banda = Media(1, InpBandaN, banda_media);
   bool hay_bv    = DesvRetornos(1, InpBandaN, bv);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(hay_tend && hay_banda && hay_bv)
        {
         double banda = banda_media - InpKSd * bv * banda_media;
         //--- La tercera condicion es la vela alcista, no un indicador.
         if(cierre > tendencia && cierre < banda && cierre > abre)
           {
            entrada = true; dentro = true; barras = 0;
            stop = bajo - InpStopMult * (alto - bajo);
           }
        }
     }
   else
     {
      barras++;
      bool revierte = hay_banda && (cierre > banda_media);
      if(revierte || barras >= InpHoldMax || cierre < stop)
        { salida = true; dentro = false; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
