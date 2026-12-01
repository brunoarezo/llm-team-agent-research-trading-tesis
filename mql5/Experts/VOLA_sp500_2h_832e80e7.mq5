//+------------------------------------------------------------------+
//| VOLA_sp500_2h_832e80e7.mq5                                       |
//| Compra tras contraccion del rango corto frente al largo, con     |
//| la tendencia a favor, en el S&P 500. Sale solo por tiempo.       |
//|                                                                  |
//| LAS TRES REFERENCIAS LLEVAN shift(1); EL CIERRE NO               |
//|   `range_short`, `range_long` y `sma_trend` son medias que       |
//|   TERMINAN en la barra anterior. Pero `above_trend` compara el   |
//|   cierre de la barra ACTUAL contra esa media desplazada:         |
//|   `close > sma_trend.shift(1)`. Desplazar tambien el cierre, o   |
//|   no desplazar la media, cambia la senal en los cruces.          |
//|                                                                  |
//| LA SALIDA ES SOLO POR TIEMPO                                     |
//|   `bars_since_entry >= hold_bars`, contando desde 1 en la barra  |
//|   siguiente a la entrada. No hay stop ni objetivo. La maquina    |
//|   de estados es if/else: la barra que sale no reentra.           |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNShort   = 5;                  // n_short
input int      InpNLong    = 40;                 // n_long
input double   InpRatio    = 0.7256188727769748; // ratio
input int      InpNTrend   = 80;                 // n_trend
input int      InpHoldBars = 17;                 // hold_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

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

//--- Media simple del rango (high - low) de `n` barras terminando en `desp`.
bool MediaRango(const int desp, const int n, double &salida)
  {
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   if(CopyLow(_Symbol,  _Period, desp, n, l) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (h[k] - l[k]);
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

   //--- Las tres referencias EXCLUYEN la barra que decide: empiezan en la 2.
   double rango_corto = 0.0, rango_largo = 0.0, sma = 0.0;
   bool hay_corto = MediaRango(2, InpNShort, rango_corto);
   bool hay_largo = MediaRango(2, InpNLong,  rango_largo);
   bool hay_sma   = Media(2, InpNTrend, sma);

   bool contraccion = hay_corto && hay_largo && (rango_corto < InpRatio * rango_largo);
   bool tendencia   = hay_sma && (c1 > sma);
   bool condicion   = contraccion && tendencia;

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      if(barras >= InpHoldBars)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }
   else if(condicion)
     {
      entrada = true;
      dentro  = true;
      barras  = 0;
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
