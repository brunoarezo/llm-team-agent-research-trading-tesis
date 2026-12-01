//+------------------------------------------------------------------+
//| VOLA_ndx_4h_4a352370.mq5                                         |
//| Compra tras dos cierres bajistas consecutivos con contraccion    |
//| del volumen de tics en el Nasdaq; sale al superar el maximo de   |
//| las dos velas o por tiempo.                                      |
//|                                                                  |
//| TODA LA SENAL MIRA LAS BARRAS ANTERIORES, NO LA QUE DECIDE       |
//|   Las dos velas bajistas son i-1 e i-2, el volumen comparado es  |
//|   el de i-1, la media de volumen termina en i-2                  |
//|   (`volume.shift(2).rolling(vol_n)`) y la SMA es la que termina  |
//|   en i-1 contra el cierre de i-1. De la barra i solo se usa el   |
//|   cierre, y solo para la salida.                                 |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS                                         |
//|   `df["volume"]` es el del parquet, que la siembra mete en el    |
//|   tick_volume de las M1 sinteticas. Se lee con iTickVolume y     |
//|   CopyTickVolume, nunca con el volumen real.                     |
//|                                                                  |
//| EL NIVEL DE SALIDA ES EL MAXIMO DE LAS DOS VELAS DE LA SENAL     |
//|   `max(high[i-1], high[i-2])`, fijado en la entrada. Sale con    |
//|   `close > nivel` o con `bars_held >= hold_max`, y la barra que  |
//|   sale hace `continue`: no reentra.                              |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpTickRatio = 1.1901575464773158; // tick_ratio
input int      InpVolN      = 14;                 // vol_n
input int      InpMaN       = 21;                 // ma_n
input int      InpHoldMax   = 10;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro       = false;
int    barras       = 0;
double nivel_salida = 0.0;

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

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   double o2 = iOpen(_Symbol,  _Period, 2);
   double c3 = iClose(_Symbol, _Period, 3);
   double o3 = iOpen(_Symbol,  _Period, 3);
   double h2 = iHigh(_Symbol,  _Period, 2);
   double h3 = iHigh(_Symbol,  _Period, 3);
   if(c1 <= 0.0)
      return;

   //--- Las dos velas bajistas: i-1 e i-2.
   bool hay_velas  = (c2 > 0.0 && c3 > 0.0);
   bool dos_bajistas = hay_velas && (c2 < o2) && (c3 < o3);

   //--- Volumen de i-1 contra la media que TERMINA en i-2.
   double vol2   = (double)iTickVolume(_Symbol, _Period, 2);
   double vol_ma = 0.0;
   bool hay_vm   = MediaVolumen(3, InpVolN, vol_ma);
   bool contraccion = hay_vm && (vol2 < InpTickRatio * vol_ma);

   //--- Cierre de i-1 bajo la SMA que termina en i-1.
   double sma2 = 0.0;
   bool hay_sma = Media(2, InpMaN, sma2);
   bool bajo_sma = hay_sma && (c2 < sma2);

   bool entrada_cruda = dos_bajistas && contraccion && bajo_sma;
   double nivel = MathMax(h2, h3);

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      if(c1 > nivel_salida || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }

   //--- `continue` en el fuente: la barra que sale no reentra.
   if(!salida && !dentro && entrada_cruda && hay_velas)
     {
      entrada      = true;
      dentro       = true;
      barras       = 0;
      nivel_salida = nivel;
     }

   //--- Conflicto: 0 barras. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
