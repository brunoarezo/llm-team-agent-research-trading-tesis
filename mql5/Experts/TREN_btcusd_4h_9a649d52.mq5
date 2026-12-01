//+------------------------------------------------------------------+
//| TREN_btcusd_4h_9a649d52.mq5                                      |
//| Ruptura del maximo de cierres de donchian_n barras en btcusd 4h, |
//| confirmada por volumen de tics sobre vol_mult veces su media.    |
//| Sale por ruptura del minimo de cierres de exit_n barras.         |
//|                                                                  |
//| LOS CANALES SON SOBRE CIERRES DESPLAZADOS                        |
//|   `close.shift(1).rolling(n).max()/.min()`: ventanas de n        |
//|   cierres que terminan en la barra ANTERIOR (desp+1).            |
//|                                                                  |
//| LA MEDIA DE VOLUMEN SI INCLUYE LA BARRA QUE DECIDE               |
//|   `volume.rolling(vol_window).mean()` sin shift, y se compara     |
//|   `volume > vol_avg * vol_mult` (producto, no cociente).         |
//|                                                                  |
//| SIN ESTADO PROPIO: no hace falta Calentar().                     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (medido en Python).  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 21;                    // donchian_n
input int      InpVolWindow = 47;                    // vol_window
input double   InpVolMult   = 1.2637290694004255;    // vol_mult
input int      InpExitN     = 26;                    // exit_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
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

   double cl  = iClose(_Symbol, _Period, 1);
   long   vol = iVolume(_Symbol, _Period, 1);
   if(cl <= 0.0)
      return;

   double dh = 0.0, el = 0.0, va = 0.0;
   bool hay_dh = MaxCierres(2, InpDonchianN, dh);
   bool hay_el = MinCierres(2, InpExitN, el);
   bool hay_va = MediaVolumen(1, InpVolWindow, va);

   bool entrada = hay_dh && hay_va && (cl > dh) && ((double)vol > va * InpVolMult);
   bool salida  = hay_el && (cl < el);

   //--- Conflicto: 0 barras medidas en Python. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
