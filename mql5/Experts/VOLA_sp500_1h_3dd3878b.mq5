//+------------------------------------------------------------------+
//| VOLA_sp500_1h_3dd3878b.mq5                                       |
//| Compra tras una expansion de rango con cierre recuperado en la   |
//| parte alta de la vela, todavia bajo la media, en el S&P 500.     |
//|                                                                  |
//| EL RANGO MEDIO EXCLUYE LA BARRA QUE DECIDE                       |
//|   `rng.rolling(range_n).mean().shift(1)`: la referencia son las  |
//|   32 barras ANTERIORES, para que la propia vela expandida no     |
//|   infle su umbral. La media de cierres, en cambio, no lleva      |
//|   shift e incluye la barra actual, tanto en la entrada           |
//|   (`close < ma`) como en la salida (`close > ma`).               |
//|                                                                  |
//| LA POSICION DEL CIERRE ES NaN SI EL RANGO ES CERO                |
//|   `rng.replace(0, nan)`: una vela sin rango no da senal.         |
//|                                                                  |
//| EL PLAZO ES ABSOLUTO: `i >= entry_i + hold_bars`                 |
//|   Equivale a contar barras dentro de la posicion empezando en 1  |
//|   la barra siguiente a la entrada, y salir cuando el contador    |
//|   llega a hold_bars. El `continue` mientras esta en posicion     |
//|   hace que la barra que sale no reentre.                         |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpRangeN    = 32;                 // range_n
input double   InpRangeMult = 1.8255421566700303; // range_mult
input double   InpClosePos  = 0.7479167645758716; // close_pos
input int      InpMaN       = 20;                 // ma_n
input int      InpHoldBars  = 24;                 // hold_bars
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
   double h1 = iHigh(_Symbol,  _Period, 1);
   double l1 = iLow(_Symbol,   _Period, 1);
   if(c1 <= 0.0)
      return;

   //--- El rango medio EXCLUYE la barra que decide: empieza en la 2.
   double rango_medio = 0.0, ma = 0.0;
   bool hay_rango = MediaRango(2, InpRangeN, rango_medio);
   bool hay_ma    = Media(1, InpMaN, ma);

   double rng = h1 - l1;
   bool expansion = hay_rango && (rng > InpRangeMult * rango_medio);
   bool recuperado = (rng > 0.0) && ((c1 - l1) / rng > InpClosePos);
   bool bajo_ma    = hay_ma && (c1 < ma);
   bool entrada_cruda = expansion && recuperado && bajo_ma;

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;                                          // i - entry_i
      bool objetivo = hay_ma && (c1 > ma);
      if(barras >= InpHoldBars || objetivo)
        {
         salida = true;
         dentro = false;
        }
      //--- `continue`: en posicion nunca se evalua la entrada.
     }
   else if(entrada_cruda)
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
