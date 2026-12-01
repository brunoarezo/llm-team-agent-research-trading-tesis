//+------------------------------------------------------------------+
//| TREN_xauusd_4h_78f72e91.mq5                                      |
//| Ruptura del canal de cierres en el oro con filtro de pendiente   |
//| de la media larga; salida por canal inferior corto o por plazo.  |
//|                                                                  |
//| LOS DOS CANALES VAN DESPLAZADOS, LA MEDIA NO                     |
//|   `close.shift(1).rolling(n)`: el canal de entrada y el de salida|
//|   se leen desde la barra 2. La media larga incluye la barra 1.   |
//|                                                                  |
//| LA PENDIENTE ES CONTRA LA MISMA MEDIA sma_long // 2 BARRAS ATRAS |
//|   `sma_l - sma_l.shift(sma_long // 2) > 0`: con 185, la media    |
//|   que termina en la barra 1 + 92. La division entera de MQL5 es  |
//|   la misma que `//` para positivos.                              |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES LA DEL FUENTE                           |
//|   Solo entra estando plano y solo sale estando dentro: entradas y|
//|   salidas alternan y coinciden con el motor. `barras` sube en    |
//|   cada barra dentro y se compara `>= hold_max` en esa barra.     |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0. Primera entrada  |
//| de Python el 2018-10-11, despues del arranque: sin Calentar().   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCanalN   = 42;    // canal_n
input int      InpSmaLong  = 185;   // sma_long
input int      InpSalidaN  = 8;     // salida_n
input int      InpHoldMax  = 39;    // hold_max
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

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

//--- Maximo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- Minimo de `n` cierres terminando en `desp`.
bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal_alto = 0.0, canal_bajo = 0.0, sma = 0.0, sma_lag = 0.0;
   bool hay_alto = MaxCierres(2, InpCanalN, canal_alto);
   bool hay_bajo = MinCierres(2, InpSalidaN, canal_bajo);
   bool hay_sma  = Media(1, InpSmaLong, sma);
   bool hay_lag  = Media(1 + InpSmaLong / 2, InpSmaLong, sma_lag);

   bool ruptura   = hay_alto && (c1 > canal_alto);
   bool pendiente = hay_sma && hay_lag && ((sma - sma_lag) > 0.0);
   bool cruda     = ruptura && pendiente;
   bool quiebre   = hay_bajo && (c1 < canal_bajo);

   //--- Maquina de estados del Python.
   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      if(quiebre || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }

   //--- Conflicto: 0 barras en el fuente. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
