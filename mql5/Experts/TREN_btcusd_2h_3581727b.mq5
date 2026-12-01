//+------------------------------------------------------------------+
//| TREN_btcusd_2h_3581727b.mq5                                      |
//| Ruptura del maximo de don_n barras en btcusd, confirmada por       |
//| expansion de volumen de tics frente a su propia media. Sale por    |
//| ruptura del canal de minimos de exit_n barras.                     |
//|                                                                   |
//| LOS CANALES Y LA MEDIA DE VOLUMEN EXCLUYEN LA BARRA ACTUAL         |
//|   `high.rolling(don_n).max().shift(1)`, `low.rolling(exit_n)       |
//|   .min().shift(1)` y `volume.rolling(vol_n).mean().shift(1)`:       |
//|   las tres ventanas terminan en la barra ANTERIOR (desp+1).        |
//|   vol_ratio compara el volumen de la barra ACTUAL contra esa        |
//|   media desplazada.                                                |
//|                                                                   |
//| SIN ESTADO PROPIO: todo se recalcula con CopyXxx en cada barra,    |
//|   no hace falta Calentar().                                        |
//|                                                                   |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonN    = 24;                    // don_n
input int      InpVolN    = 18;                     // vol_n
input double   InpVolMult = 1.4099247647017599;     // vol_mult
input int      InpExitN   = 30;                     // exit_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaximoHighs(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   double v = h[0];
   for(int k = 1; k < n; k++) if(h[k] > v) v = h[k];
   salida = v;
   return(true);
  }

bool MinimoLows(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   double v = l[0];
   for(int k = 1; k < n; k++) if(l[k] < v) v = l[k];
   salida = v;
   return(true);
  }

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

   double cl = iClose(_Symbol, _Period, 1);
   long   vol = iVolume(_Symbol, _Period, 1);
   if(cl <= 0.0)
      return;

   double high_prev = 0.0, low_exit_prev = 0.0, vol_avg_prev = 0.0;
   bool hay_high = MaximoHighs(2, InpDonN, high_prev);
   bool hay_low  = MinimoLows(2, InpExitN, low_exit_prev);
   bool hay_vol  = MediaVolumen(2, InpVolN, vol_avg_prev);

   bool breakout      = hay_high && (cl > high_prev);
   bool vol_expansion = hay_vol  && ((double)vol > (InpVolMult * vol_avg_prev));
   bool entrada = breakout && vol_expansion;

   bool salida = hay_low && (cl < low_exit_prev);

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
