//+------------------------------------------------------------------+
//| MEAN_ndx_2h_cd77dbe9.mq5                                         |
//| Compra del retroceso del Nasdaq contra la banda inferior, solo   |
//| mientras la tendencia larga siga por debajo del precio.          |
//|                                                                  |
//| LA DESVIACION ES DE LOS CIERRES, NO DE LOS RETORNOS              |
//|   `close.rolling(ma_n).std()`: desviacion tipica de los precios, |
//|   en unidades de precio, sin escalar por nada.                   |
//|                                                                  |
//|   Sus hermanas `MEAN_eurgbp_4h_d95758f6` y                       |
//|   `MEAN_ndx_4h_64012e80` usan la otra: la de los RETORNOS        |
//|   multiplicada por la media. Las tres llaman "banda inferior" a  |
//|   cosas distintas.                                               |
//|                                                                  |
//| ddof=1: `std()` de pandas divide por n-1.                        |
//|                                                                  |
//| DOS MEDIAS DE LONGITUD MUY DISTINTA: 10 para la banda y 300 para |
//| la tendencia, que es la que fija cuando se puede operar.         |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: el fuente usa if/else.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaN      = 10;                  // ma_n
input double   InpBandMult = 2.4337642262997674;  // band_mult
input int      InpTrendMa  = 300;                 // trend_ma
input int      InpHoldMax  = 38;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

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

//--- Media y desviacion ddof=1 de los CIERRES.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double media = 0.0, desv = 0.0, tendencia = 0.0;
   bool hay_banda = MediaYDesv(1, InpMaN, media, desv);
   bool hay_tend  = Media(1, InpTrendMa, tendencia);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(hay_banda && hay_tend)
        {
         double banda = media - InpBandMult * desv;
         if(cierre < banda && cierre > tendencia)
           { entrada = true; dentro = true; barras = 0; }
        }
     }
   else
     {
      barras++;
      if((hay_banda && cierre > media) || barras >= InpHoldMax)
        { salida = true; dentro = false; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
