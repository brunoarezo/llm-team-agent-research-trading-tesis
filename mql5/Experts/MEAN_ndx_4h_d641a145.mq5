//+------------------------------------------------------------------+
//| MEAN_ndx_4h_d641a145.mq5                                         |
//| Port de "Compra de la sobreventa de RSI de plazo corto en el     |
//| Nasdaq en 4h dentro de tendencia alcista de plazo largo".        |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| ESTE RSI USA ewm CON adjust=False: ES LA RECURSION SIMPLE        |
//|   `gain.ewm(alpha=1/n, min_periods=n, adjust=False)`. NO es el   |
//|   `adjust=True` de `EwmMedia` ni de MEAN_sp500_4h_1e45ee09 (que  |
//|   es un cociente de sumas). Aqui pandas siembra y_0 = x_0 con la |
//|   primera diferencia valida y despues y = a*x + (1-a)*y. Tampoco |
//|   es Wilder ni `iRSI`: la semilla es distinta.                   |
//|                                                                  |
//|   Como arrastra desde el primer dato, se recalcula cada barra    |
//|   sobre una cola de COLA_EWM barras sembrando con la primera     |
//|   diferencia de la cola. Con alpha=1/3 el peso a 800 barras es   |
//|   (2/3)^800, cero en double; si el terminal da menos barras, la  |
//|   cola empieza en la primera de la serie y es exactamente pandas.|
//|                                                                  |
//|   `min_periods=n`: hacen falta n diferencias validas, o sea n+1  |
//|   cierres. `avg_loss == 0` da RSI 100 aunque la ganancia sea 0.  |
//|                                                                  |
//| EL MAXIMO PREVIO SE CONGELA AL ENTRAR                            |
//|   `entry_prior_high5 = prior_high5[i]` en la barra de entrada:   |
//|   el maximo de los 5 cierres ANTERIORES a esa barra (de la 2 a   |
//|   la 6). La salida por ruptura compara contra ese valor fijo.    |
//|   Si era NaN al entrar, esa salida no existe para esa operacion. |
//|                                                                  |
//| ENTRADAS Y SALIDAS FILTRADAS POR EL ESTADO                       |
//|   `if not in_position: ... else: ...`. Medido: 517 entradas, 517 |
//|   salidas, 0 conflictos.                                         |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpRsiN    = 3;                   // periodo del RSI (rsi_n)
input int      InpTrendN  = 194;                 // media de tendencia (trend_n)
input double   InpRsiBuy  = 39.527957643036835;  // RSI de compra (rsi_buy)
input double   InpRsiSell = 72.07164087590208;   // RSI de venta (rsi_sell)
input int      InpHoldMax = 28;                  // tope de barras en posicion (hold_max)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

// Cola de la recursion. (1 - 1/3)^800 es cero en double.
#define COLA_EWM 800
// Fijo del fuente: `close.shift(1).rolling(5).max()`.
#define PRIOR_N  5

CTesisArnes arnes;

bool   siguiendo       = false;
int    barras_dentro   = 0;
bool   hay_maximo_prev = false;
double maximo_prev     = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Maximo de `n` cierres terminando en `desp`.
bool MaximoCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//+------------------------------------------------------------------+
//| RSI con `ewm(alpha=1/n, min_periods=n, adjust=False)`.           |
//| Recursion simple sembrada con la primera diferencia de la cola.  |
//+------------------------------------------------------------------+
bool RsiRecursivo(const int desp, const int n, double &salida)
  {
   double c[];
   int got = CopyClose(_Symbol, _Period, desp, COLA_EWM + 1, c);
   if(got < n + 1) return(false);           // min_periods=n diferencias

   double a = 1.0 / n;
   double g = 0.0, p = 0.0;
   for(int k = 1; k < got; k++)
     {
      double d = c[k] - c[k - 1];
      double gain = (d > 0.0) ?  d : 0.0;
      double loss = (d < 0.0) ? -d : 0.0;
      if(k == 1) { g = gain; p = loss; }    // y_0 = x_0
      else
        {
         g = a * gain + (1.0 - a) * g;
         p = a * loss + (1.0 - a) * p;
        }
     }
   if(p == 0.0)
     {
      // `rsi.where(avg_loss != 0, 100)`: 100 aunque la ganancia sea 0.
      salida = 100.0;
      return(true);
     }
   double rs = g / p;
   salida = 100.0 - (100.0 / (1.0 + rs));
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double rsi, sma;
   bool hay_rsi = RsiRecursivo(1, InpRsiN, rsi);
   bool hay_sma = MediaCierres(1, InpTrendN, sma);

   bool entrada = false, salida = false;

   if(!siguiendo)
     {
      if(hay_rsi && rsi < InpRsiBuy && hay_sma && cierre > sma)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
         // Congelado al entrar: maximo de los 5 cierres previos (2..6).
         hay_maximo_prev = MaximoCierres(2, PRIOR_N, maximo_prev);
        }
     }
   else
     {
      barras_dentro++;
      bool por_rsi     = hay_rsi && (rsi > InpRsiSell);
      bool por_ruptura = hay_maximo_prev && (cierre > maximo_prev);
      bool por_tiempo  = barras_dentro >= InpHoldMax;
      if(por_rsi || por_ruptura || por_tiempo)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
         hay_maximo_prev = false;
        }
     }

   //--- Conflicto: 0 barras medidas (filtradas por el estado).
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
