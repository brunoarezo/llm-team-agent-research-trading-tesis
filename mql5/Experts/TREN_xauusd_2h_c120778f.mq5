//+------------------------------------------------------------------+
//| TREN_xauusd_2h_c120778f.mq5                                      |
//| Seguimiento de tendencia del oro por ruptura de canal de         |
//| Donchian con confirmacion de pendiente de una media larga.       |
//|                                                                  |
//| LOS DOS CANALES SE DERIVAN DE canal_entrada, NO SON INPUTS       |
//|   `canal_salida = max(2, round(canal_entrada*canal_salida_frac))`|
//|   y `lag = max(1, round(media_larga*pendiente_lag_frac))` se     |
//|   calculan UNA vez en OnInit, igual que el fuente los calcula al |
//|   llamar a indicators(). MathRound coincide con el round() de    |
//|   Python salvo en el empate exacto a mitad de entero, que estos  |
//|   parametros irracionales no producen.                           |
//|                                                                  |
//| LOS DOS CANALES VAN DESPLAZADOS, LA MEDIA LARGA NO                |
//|   `close.shift(1).rolling(...)`: se leen desde la barra 2. La    |
//|   media larga (`sma_larga`) SI incluye la barra que decide.      |
//|                                                                  |
//| LA PENDIENTE COMPARA LA MEDIA DE HOY CONTRA LA MEDIA DE HACE      |
//| `lag` BARRAS, NO CONTRA SU VALOR ANTERIOR EN 1                    |
//|   `sma_larga - sma_larga.shift(lag)`.                            |
//|                                                                  |
//| SIN MAQUINA DE ESTADOS: 0 conflictos, guarda por uniformidad.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCanalEntrada     = 33;                   // canal_entrada
input double   InpCanalSalidaFrac  = 0.20074400325465658;  // canal_salida_frac
input int      InpMediaLarga       = 99;                   // media_larga
input double   InpPendienteLagFrac = 0.4562575684852785;   // pendiente_lag_frac
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int CanalSalida = 0;
int Lag         = 0;

int OnInit()
  {
   CanalSalida = (int)MathMax(2.0, MathRound(InpCanalEntrada * InpCanalSalidaFrac));
   Lag         = (int)MathMax(1.0, MathRound(InpMediaLarga * InpPendienteLagFrac));
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double donchian_high = 0.0, donchian_low = 0.0, sma_larga = 0.0, sma_larga_lag = 0.0;
   bool hay_dh  = MaxCierres(2, InpCanalEntrada, donchian_high);
   bool hay_dl  = MinCierres(2, CanalSalida, donchian_low);
   bool hay_sma = MediaCierres(1, InpMediaLarga, sma_larga);
   bool hay_lag = MediaCierres(1 + Lag, InpMediaLarga, sma_larga_lag);

   bool pendiente_positiva = hay_sma && hay_lag && ((sma_larga - sma_larga_lag) > 0.0);
   bool pendiente_negativa = hay_sma && hay_lag && ((sma_larga - sma_larga_lag) < 0.0);

   bool ruptura_alcista = hay_dh && (c1 > donchian_high);
   bool ruptura_bajista = hay_dl && (c1 < donchian_low);

   bool entrada = ruptura_alcista && pendiente_positiva;
   bool salida  = ruptura_bajista || pendiente_negativa;

   //--- Conflicto: 0 barras en el fuente. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
