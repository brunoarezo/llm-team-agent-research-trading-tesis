//+------------------------------------------------------------------+
//| TREN_xauusd_4h_f4b0d3ab.mq5                                      |
//| Continuacion de tendencia del oro: cruce alcista del cierre      |
//| sobre la media rapida con la lenta subiendo; salida por cierre   |
//| bajo la rapida o por plazo desde la ultima senal.                |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA ULTIMA SENAL DE ENTRADA, NO DESDE LA    |
//| POSICION                                                         |
//|   `last_entry_pos = where(entries, pos, nan).ffill()`: el        |
//|   contador se reinicia en cada senal CRUDA de entrada, haya      |
//|   abierto el motor o no, y vale 0 en la propia barra de senal.   |
//|   `max_hold_exit = bars_since >= max_hold`. Un contador ligado a |
//|   la posicion daria otra cosa en cuanto cayera una senal estando |
//|   ya dentro. Antes de la primera senal no hay salida por plazo.  |
//|                                                                  |
//| EL CRUCE USA LA MEDIA RAPIDA DE LA BARRA ANTERIOR                |
//|   `close > sma_fast & close.shift(1) <= sma_fast.shift(1)`: el   |
//|   cierre de la barra 2 contra la media de fast_n que termina en  |
//|   la barra 2, no contra la de la barra 1. `<=`, no `<`.          |
//|                                                                  |
//| ENTRADAS Y SALIDAS CRUDAS                                        |
//|   0 conflictos segun el .md: `close > sma_fast` y                |
//|   `close < sma_fast` se excluyen, y en la barra de senal el      |
//|   plazo vale 0. La guarda queda igual.                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSlowN   = 160;  // slow_n
input int      InpFastN   = 19;   // fast_n
input int      InpSlopeN  = 23;   // slope_n
input int      InpMaxHold = 77;   // max_hold
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int g_desde = -1;   // barras desde la ultima SENAL de entrada; -1 = ninguna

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
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0)
      return;

   double lenta = 0.0, lenta_atras = 0.0, rapida = 0.0, rapida_prev = 0.0;
   bool hay_lenta  = Media(1, InpSlowN, lenta);
   bool hay_atras  = Media(1 + InpSlopeN, InpSlowN, lenta_atras);
   bool hay_rapida = Media(1, InpFastN, rapida);
   bool hay_rprev  = Media(2, InpFastN, rapida_prev);

   bool tendencia = hay_lenta && hay_atras && (c1 > lenta) && ((lenta - lenta_atras) > 0.0);
   bool cruce     = hay_rapida && hay_rprev && (c2 > 0.0) && (c1 > rapida) && (c2 <= rapida_prev);

   bool entrada = tendencia && cruce;

   //--- El plazo cuenta desde la ultima SENAL, y vale 0 en su barra.
   if(g_desde >= 0) g_desde++;
   if(entrada)      g_desde = 0;

   bool cruce_abajo = hay_rapida && (c1 < rapida);
   bool plazo       = (g_desde >= 0) && (g_desde >= InpMaxHold);
   bool salida      = cruce_abajo || plazo;

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
