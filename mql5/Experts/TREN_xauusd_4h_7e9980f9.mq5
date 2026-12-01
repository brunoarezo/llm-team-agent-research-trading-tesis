//+------------------------------------------------------------------+
//| TREN_xauusd_4h_7e9980f9.mq5                                      |
//| Tendencia del oro con filtro de pendiente porcentual de la media |
//| lenta; salida por cruce bajo la media rapida o al perder la      |
//| pendiente.                                                       |
//|                                                                  |
//| SIN ESTADO: SENALES VECTORIZADAS                                 |
//|   entries = close > lenta & pendiente & close > rapida           |
//|   exits   = close < rapida | ~pendiente                          |
//|                                                                  |
//| LA PENDIENTE ES PORCENTUAL CONTRA LA MEDIA slope_bars ATRAS      |
//|   `(lenta - lenta.shift(slope_bars)) / lenta.shift(...) * 100`,  |
//|   en ese orden de operaciones. Con NaN en el calentamiento la    |
//|   pendiente es falsa y `~` la vuelve salida: inocuo, plano.      |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0 (la entrada exige |
//| la pendiente y close > rapida). La guarda queda por regla.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSlow        = 82;                   // slow
input int      InpFast        = 30;                   // fast
input int      InpSlopeBars   = 14;                   // slope_bars
input double   InpMinSlopePct = 0.4124273387673798;   // min_slope_pct
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double lenta = 0.0, rapida = 0.0, lenta_prev = 0.0;
   bool hay_lenta  = Media(1, InpSlow, lenta);
   bool hay_rapida = Media(1, InpFast, rapida);
   bool hay_prev   = Media(1 + InpSlopeBars, InpSlow, lenta_prev);

   bool sube = false;
   if(hay_lenta && hay_prev && lenta_prev != 0.0)
      sube = ((lenta - lenta_prev) / lenta_prev * 100.0 > InpMinSlopePct);

   bool entrada = hay_lenta && (c1 > lenta) && sube && hay_rapida && (c1 > rapida);
   bool salida  = (hay_rapida && (c1 < rapida)) || !sube;

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
