//+------------------------------------------------------------------+
//| TREN_xauusd_4h_96dc2cdd.mq5                                      |
//| Continuacion de tendencia del oro por retroceso a la media       |
//| rapida y ruptura del maximo de la barra anterior.                |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 265 VECES SOBRE 240 OPS      |
//|   Las dos senales son CRUDAS: la salida `close < sma_rapido |    |
//|   close < sma_tend` se emite en 6.864 de 12.244 barras, asi que  |
//|   coincide con la entrada muy a menudo (la entrada exige un      |
//|   retroceso reciente, que suele dejar el cierre cerca de la      |
//|   media rapida). `from_signals` va sin `conflict_mode`: en esas  |
//|   barras el motor NO abre ni cierra. Sin la guarda, el port no   |
//|   se parece en nada al Python.                                   |
//|                                                                  |
//| EL TOQUE SE MIRA EN LAS retro_n BARRAS PREVIAS, CON min_periods=1|
//|   `(low <= sma_rapido).shift(1).rolling(retro_n, min_periods=1)  |
//|   .max()`: alguna de las barras 2..1+retro_n tuvo low <= su      |
//|   media rapida. Una barra sin media cuenta como False (astype    |
//|   float de una comparacion con NaN da 0.0), y con min_periods=1  |
//|   basta con que exista una barra previa.                         |
//|                                                                  |
//| LA RUPTURA ES CONTRA EL HIGH DE LA BARRA ANTERIOR                |
//|   `close > high.shift(1)`: cierre de la barra 1 contra el maximo |
//|   de la barra 2.                                                 |
//|                                                                  |
//| LA PENDIENTE COMPARA LA MEDIA CON SU VALOR slope_lookback ATRAS  |
//|   `sma_tend > sma_tend.shift(slope_lookback)`, estricto.         |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaTend        = 136;  // ma_tend
input int      InpMaRapido      = 30;   // ma_rapido
input int      InpRetroN        = 5;    // retro_n
input int      InpSlopeLookback = 20;   // slope_lookback
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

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
   double h2 = iHigh(_Symbol, _Period, 2);
   if(c1 <= 0.0)
      return;

   double tend = 0.0, tend_ref = 0.0, rapida = 0.0;
   bool hay_tend = Media(1, InpMaTend, tend);
   bool hay_ref  = Media(1 + InpSlopeLookback, InpMaTend, tend_ref);
   bool hay_rap  = Media(1, InpMaRapido, rapida);

   bool tendencia = hay_tend && hay_ref && (c1 > tend) && (tend > tend_ref);

   //--- Toque en alguna de las barras 2..1+retro_n. Ver la cabecera.
   bool retroceso = false;
   for(int k = 2; k <= 1 + InpRetroN; k++)
     {
      double r = 0.0;
      double lk = iLow(_Symbol, _Period, k);
      if(lk > 0.0 && Media(k, InpMaRapido, r) && lk <= r)
        { retroceso = true; break; }
     }

   bool ruptura = (h2 > 0.0) && (c1 > h2);

   bool entrada = tendencia && retroceso && ruptura;
   bool salida  = (hay_rap && c1 < rapida) || (hay_tend && c1 < tend);

   //--- Conflicto: 265 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
