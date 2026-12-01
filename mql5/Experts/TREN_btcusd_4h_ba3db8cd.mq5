//+------------------------------------------------------------------+
//| TREN_btcusd_4h_ba3db8cd.mq5                                      |
//| Ruptura del maximo de ventana_canal barras en btcusd 4h, con     |
//| volumen de tics sobre mult_tics veces su media previa y cierre   |
//| sobre la media de ventana_tendencia. Sale por perforacion del    |
//| minimo de trail_barras barras anteriores.                        |
//|                                                                  |
//| CANAL, MEDIA DE VOLUMEN Y TRAILING EXCLUYEN LA BARRA QUE DECIDE  |
//|   `high.rolling(n).max().shift(1)`, `volume.rolling(n).mean()    |
//|   .shift(1)` y `low.rolling(trail).min().shift(1)`: terminan en  |
//|   desp+1. La media de tendencia SI incluye la barra (desp).      |
//|                                                                  |
//| LA PARTICIPACION ES UN COCIENTE                                  |
//|   `volume / vol_media_prev > mult_tics`: se divide y se compara, |
//|   no se multiplica el umbral (el redondeo no es el mismo). Media |
//|   cero daria inf o NaN en pandas; el volumen minimo del dataset  |
//|   es 1, asi que no ocurre, pero se trata igual que pandas.       |
//|                                                                  |
//| SIN ESTADO PROPIO: no hace falta Calentar().                     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (medido en Python).  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVentanaCanal     = 26;                    // ventana_canal
input double   InpMultTics         = 1.2573057035675153;    // mult_tics
input int      InpVentanaTendencia = 97;                    // ventana_tendencia
input int      InpTrailBarras      = 8;                     // trail_barras
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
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

   double canal = 0.0, vm = 0.0, tend = 0.0, trail = 0.0;
   bool hay_canal = MaxAltos(2, InpVentanaCanal, canal);
   bool hay_vm    = MediaVolumen(2, InpVentanaCanal, vm);
   bool hay_tend  = Media(1, InpVentanaTendencia, tend);
   bool hay_trail = MinBajos(2, InpTrailBarras, trail);

   //--- vol / 0 en pandas: inf si vol > 0 (pasa el umbral), NaN si 0.
   bool participacion = false;
   if(hay_vm)
     {
      if(vm > 0.0) participacion = ((double)vol / vm > InpMultTics);
      else         participacion = (vol > 0);
     }

   bool entrada = hay_canal && hay_tend && participacion
                  && (cl > canal) && (cl > tend);
   bool salida  = hay_trail && (cl < trail);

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
