//+------------------------------------------------------------------+
//| BREA_ndx_2h_647ef3a6.mq5                                         |
//| Continuacion de ruptura de maximos de N cierres en el Nasdaq 2h  |
//| con filtro de tendencia larga y expansion de volumen de tics.    |
//|                                                                  |
//| TRES VENTANAS DESPLAZADAS Y UNA QUE NO                           |
//|   `rolling(n).max().shift(1)`, `rolling(n).mean().shift(1)` del  |
//|   volumen y `rolling(n).min().shift(1)`: desplazar despues de la |
//|   ventana es lo mismo que antes, las tres van de la barra 2 a la |
//|   n+1. La media de tendencia NO lleva shift: empieza en la 1.    |
//|                                                                  |
//| EL VOLUMEN QUE SE COMPARA ES EL DE LA BARRA QUE DECIDE           |
//|   `volume > mult_vol * vol_ma`: el numerador es la barra 1 y la  |
//|   media EXCLUYE esa barra. Es volumen de tics: `CopyTickVolume`. |
//|   La media de volumen y el canal comparten `n_canal`.            |
//|                                                                  |
//| LAS DOS SENALES SALEN FILTRADAS POR EL ESTADO                    |
//|   `if in_position / else`: 257 entradas, 256 salidas (la ultima  |
//|   queda abierta al final). Conflictos medidos: 0.                |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA BARRA SIGUIENTE A LA ENTRADA            |
//|   `bars_in_position` arranca en 0 y sale cuando `>= hold_max`.   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNCanal      = 42;                  // n_canal
input int      InpNTendencia  = 143;                 // n_tendencia
input double   InpMultVol     = 1.2873038356680535;  // mult_vol
input int      InpNSalida     = 22;                  // n_salida
input int      InpHoldMax     = 47;                  // hold_max
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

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

//--- Maximo y minimo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;
   double volumen = (double)iVolume(_Symbol, _Period, 1);

   double max_prev = 0.0, min_prev = 0.0, sma = 0.0, vol_ma = 0.0;
   //--- Las tres ventanas desplazadas EXCLUYEN la barra que decide.
   bool hay_max = MaxCierres(2, InpNCanal, max_prev);
   bool hay_min = MinCierres(2, InpNSalida, min_prev);
   bool hay_vol = MediaVolumen(2, InpNCanal, vol_ma);
   //--- La media de tendencia la INCLUYE.
   bool hay_sma = Media(1, InpNTendencia, sma);

   bool cond_entrada = hay_max && hay_sma && hay_vol
                       && cierre > max_prev
                       && cierre > sma
                       && volumen > InpMultVol * vol_ma;
   bool cond_salida  = hay_min && cierre < min_prev;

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
