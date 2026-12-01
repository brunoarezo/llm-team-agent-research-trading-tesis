//+------------------------------------------------------------------+
//| VOLA_sp500_4h_2617078f.mq5                                       |
//| Compra del sp500 4h tras una barra bajista de rango relativo     |
//| extremo dentro de tendencia alcista; sale al superar el maximo   |
//| de esa barra o por plazo maximo.                                 |
//|                                                                  |
//| LA SENAL SE LEE UNA BARRA MAS ATRAS: sig[i-1], NO sig[i]         |
//|   El bucle escribe la entrada en la barra i cuando la senal es   |
//|   de la barra i-1 ("entrada en la apertura de la barra siguiente |
//|   a la barra de senal"). Como el arnes ya ejecuta en la apertura |
//|   de la barra siguiente a la que decide, aqui la senal se        |
//|   calcula sobre la barra 2 y no sobre la 1. Leerla en la 1       |
//|   adelantaria todas las operaciones una barra.                   |
//|                                                                  |
//| EL OBJETIVO ES EL MAXIMO DE LA BARRA DE SENAL                    |
//|   `signal_high = high[i-1]`: el high de la barra 2 en el momento |
//|   de entrar, congelado hasta la salida. Se compara contra el     |
//|   CIERRE de cada barra, con `>` estricto.                        |
//|                                                                  |
//| EL RANGO RELATIVO SE DIVIDE POR EL CIERRE DE SU PROPIA BARRA     |
//|   `tr = (high - low) / close` - no es True Range: no mira el     |
//|   cierre anterior. Su media movil de vol_len barras INCLUYE la   |
//|   barra de senal.                                                |
//|                                                                  |
//| UNA SALIDA BLOQUEA LA ENTRADA DE LA MISMA BARRA                  |
//|   La entrada lleva `and not exits.iloc[i]` aunque `in_position`  |
//|   ya sea False: por eso hay 0 conflictos y no se reentra en la   |
//|   barra en la que se acaba de cerrar.                            |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVolLen   = 10;                  // vol_len
input double   InpKExp     = 1.4832422987870517;  // k_exp
input int      InpTrendLen = 62;                  // trend_len
input int      InpHoldBars = 18;                  // hold_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double techo  = 0.0;   // signal_high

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

//--- Media de (high-low)/close de `n` barras terminando en `desp`.
bool MediaRangoRel(const int desp, const int n, double &salida)
  {
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desp, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++)
     {
      if(c[k] <= 0.0) return(false);
      s += (h[k] - l[k]) / c[k];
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

   //--- La senal es de la barra 2. Ver la cabecera.
   double c2 = iClose(_Symbol, _Period, 2);
   double h2 = iHigh(_Symbol, _Period, 2);
   double l2 = iLow(_Symbol, _Period, 2);
   double o2 = iOpen(_Symbol, _Period, 2);

   bool cruda = false;
   if(c2 > 0.0)
     {
      double rango_rel = (h2 - l2) / c2;
      double norma = 0.0, media = 0.0;
      bool hay_norma = MediaRangoRel(2, InpVolLen, norma);
      bool hay_media = Media(2, InpTrendLen, media);
      bool expansion = hay_norma && (rango_rel > InpKExp * norma);
      bool bajista   = (c2 < o2);
      bool alcista   = hay_media && (c2 > media);
      cruda = expansion && bajista && alcista;
     }

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      bool objetivo = (c1 > techo);
      if(objetivo || barras >= InpHoldBars)
        { salida = true; dentro = false; }
     }

   //--- `and not exits.iloc[i]`: una salida en esta barra apaga la entrada.
   if(!dentro && cruda && !salida)
     {
      entrada = true;
      dentro  = true;
      techo   = h2;
      barras  = 0;
     }

   //--- Conflicto: 0 barras (la entrada se apaga si hubo salida).
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
