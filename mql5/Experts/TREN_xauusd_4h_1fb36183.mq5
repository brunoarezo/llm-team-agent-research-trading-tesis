//+------------------------------------------------------------------+
//| TREN_xauusd_4h_1fb36183.mq5                                      |
//| Seguimiento de tendencia en el oro por ruptura de canal de       |
//| Donchian largo con filtro de pendiente de doble media.           |
//|                                                                  |
//| LOS DOS CANALES EXCLUYEN LA BARRA QUE DECIDE                     |
//|   `close.shift(1).rolling(donchian_n).max()`: el canal alto de   |
//|   la barra i es el maximo de los 64 cierres ANTERIORES, no de    |
//|   los 64 que terminan en i. Sin el shift la barra se compararia  |
//|   consigo misma y `close > upper` no se cumpliria jamas. Lo      |
//|   mismo con el canal bajo de la salida, de 9 cierres.            |
//|                                                                  |
//| LA SALIDA SE EMITE SIEMPRE, ESTE O NO ABIERTA LA POSICION        |
//|   `exits = breakout_down | ma_cross_down` es cruda: 5.870 barras |
//|   de 12.244 la llevan. El motor solo la usa cuando hay posicion, |
//|   y el arnes replica eso con `Abierto()`.                        |
//|                                                                  |
//| SIN CONFLICTOS, Y NO POR CASUALIDAD                              |
//|   Medido: 0 barras con entrada y salida a la vez. La entrada     |
//|   pide `close > max(64 cierres previos)` y la salida bajista     |
//|   `close < min(9 cierres previos)`, que no pueden darse juntas;  |
//|   y `ma_diff > 0` excluye `ma_diff < 0`. La guarda queda igual,  |
//|   porque el criterio es el motor, no el argumento.               |
//|                                                                  |
//| NaN = sin senal. Con menos de 99 barras `ma_diff` no existe y en |
//| pandas `NaN > 0` y `NaN < 0` son los dos falsos: ni entra ni     |
//| sale. Con menos de 10, el canal bajo tampoco.                    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 64;                 // donchian_n
input int      InpFastMa    = 9;                  // fast_ma
input int      InpSlowMa    = 99;                 // slow_ma
input int      InpExitN     = 9;                  // exit_n
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Maximo o minimo de `n` cierres terminando en la barra `desp`.
bool Extremo(const int desp, const int n, const bool mayor, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = mayor ? c[ArrayMaximum(c)] : c[ArrayMinimum(c)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   //--- shift(1): los canales empiezan en la barra 2.
   double canal_alto = 0.0, canal_bajo = 0.0;
   bool hay_alto = Extremo(2, InpDonchianN, true,  canal_alto);
   bool hay_bajo = Extremo(2, InpExitN,     false, canal_bajo);

   double rapida = 0.0, lenta = 0.0;
   bool hay_diff = Media(1, InpFastMa, rapida) && Media(1, InpSlowMa, lenta);
   double ma_diff = hay_diff ? (rapida - lenta) : 0.0;

   bool entrada = hay_alto && (c1 > canal_alto) && hay_diff && (ma_diff > 0.0);
   bool salida  = (hay_bajo && (c1 < canal_bajo))
                  || (hay_diff && (ma_diff < 0.0));

   //--- Conflicto: 0 barras medidas. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
