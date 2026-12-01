//+------------------------------------------------------------------+
//| MEAN_ndx_4h_b0374e93.mq5                                         |
//| Port de "Compra del retroceso sobre soporte de canal largo en    |
//| ndx 4h con salida por recuperacion de media".                    |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL CANAL CORTO EXCLUYE LA BARRA QUE DECIDE                       |
//|   `close.shift(1).rolling(n_low).min()`: el minimo de los n_low  |
//|   cierres ANTERIORES, de la barra 2 a la n_low+1. Incluir la     |
//|   barra 1 haria imposible `close < rolling_low`.                 |
//|                                                                  |
//| `valid` EXIGE LOS TRES INDICADORES, TAMBIEN PARA SALIR           |
//|   La salida por recuperacion es `valid & close > sma_fast`, con  |
//|   `valid` = rolling_low, sma_trend y sma_fast no NaN. Se replica |
//|   pidiendo los tres tambien en la salida; la de tiempo no lo     |
//|   necesita.                                                      |
//|                                                                  |
//| ENTRADAS Y SALIDAS FILTRADAS POR EL ESTADO                       |
//|   `if not in_position: ... else: ...`: la barra que sale no      |
//|   reentra y no hay entrada con seguimiento abierto. Medido: 563  |
//|   entradas, 563 salidas, 0 conflictos.                           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpNLow    = 7;                   // ventana del canal corto (n_low)
input int      InpNTrend  = 205;                 // media larga (n_trend)
input int      InpNFast   = 41;                  // media rapida de salida (n_fast)
input int      InpHoldMax = 43;                  // tope de barras en posicion (hold_max)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool siguiendo     = false;
int  barras_dentro = 0;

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

//--- Minimo de `n` cierres terminando en `desp`.
bool MinimoCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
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

   double minimo, sma_trend, sma_fast;
   bool valido = MinimoCierres(2, InpNLow, minimo)       // shift(1): desde la barra 2
                 && MediaCierres(1, InpNTrend, sma_trend)
                 && MediaCierres(1, InpNFast, sma_fast);

   bool entrada = false, salida = false;

   if(!siguiendo)
     {
      if(valido && cierre < minimo && cierre > sma_trend)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      bool recuperado = valido && (cierre > sma_fast);
      if(recuperado || barras_dentro >= InpHoldMax)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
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
