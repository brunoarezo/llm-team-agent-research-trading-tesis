//+------------------------------------------------------------------+
//| BREA_xauusd_2h_50e5b124.mq5                                      |
//| Continuacion de ruptura de maximos de N barras en el oro 2h con  |
//| estructura alcista de medias y cierre en el extremo de la barra. |
//|                                                                  |
//| LOS CANALES SON DE MAXIMOS Y MINIMOS, NO DE CIERRES              |
//|   `high.shift(1).rolling(n_breakout).max()` para entrar y        |
//|   `low.shift(1).rolling(exit_n).min()` para salir: ventanas de   |
//|   la barra 2 a la n+1, ambas EXCLUYEN la barra que decide. Las   |
//|   dos medias de cierres NO llevan shift: empiezan en la 1.       |
//|                                                                  |
//| LA POSICION DEL CIERRE EN SU RANGO TIENE UN UMBRAL FIJO          |
//|   `(close - low) / (high - low) > 0.66`. Un rango cero se pasa a |
//|   NaN y la entrada se anula en esa barra.                        |
//|                                                                  |
//| LAS DOS SENALES SALEN FILTRADAS POR EL ESTADO                    |
//|   `if in_position / else`: 420 entradas, 420 operaciones.        |
//|   Conflictos medidos: 0. El plazo cuenta desde la barra          |
//|   siguiente a la entrada y sale con `>= hold_max`.               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNBreakout = 11;                  // n_breakout
input int      InpMaFast    = 6;                   // ma_fast
input int      InpMaSlow    = 21;                  // ma_slow
input int      InpExitN     = 7;                   // exit_n
input int      InpHoldMax   = 59;                  // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define POS_MIN 0.66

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

//--- Maximo de `n` maximos y minimo de `n` minimos terminando en `desp`.
bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double canal_alto = 0.0, canal_bajo = 0.0, ma_rapida = 0.0, ma_lenta = 0.0;
   //--- Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxAltos(2, InpNBreakout, canal_alto);
   bool hay_bajo = MinBajos(2, InpExitN, canal_bajo);
   //--- Las medias la INCLUYEN: empiezan en la 1.
   bool hay_fast = Media(1, InpMaFast, ma_rapida);
   bool hay_slow = Media(1, InpMaSlow, ma_lenta);

   //--- Rango cero -> NaN -> sin entrada.
   double rango = alto - bajo;
   bool pos_ok = (rango != 0.0) && ((cierre - bajo) / rango > POS_MIN);

   bool cond_entrada = hay_alto && hay_fast && hay_slow
                       && cierre > canal_alto
                       && ma_rapida > ma_lenta
                       && pos_ok;
   bool cond_salida  = hay_bajo && cierre < canal_bajo;

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      if(cond_salida || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }
   else
     {
      if(cond_entrada)
        {
         entrada = true;
         dentro = true;
         barras = 0;
        }
     }

   //--- Conflicto: 0 barras medidas; con if/else no puede haberlo.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
