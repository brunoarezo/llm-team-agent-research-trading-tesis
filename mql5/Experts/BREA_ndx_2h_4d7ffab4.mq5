//+------------------------------------------------------------------+
//| BREA_ndx_2h_4d7ffab4.mq5                                         |
//| Ruptura del maximo de N cierres en el Nasdaq 2h con salida por   |
//| minimo de canal corto o por plazo.                               |
//|                                                                  |
//| LOS DOS CANALES SON DE CIERRES, NO DE MAXIMOS/MINIMOS            |
//|   `close.shift(1).rolling(n).max()` y `.min()`: ventanas de la   |
//|   barra 2 a la n+1, ambas EXCLUYEN la barra que decide.          |
//|                                                                  |
//| LAS DOS SENALES SALEN FILTRADAS POR EL ESTADO                    |
//|   El bucle tiene `if in_position / else`: la entrada solo se     |
//|   marca estando plano y la salida solo estando dentro. 220       |
//|   entradas para 220 operaciones. Conflictos medidos: 0.          |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA BARRA SIGUIENTE A LA ENTRADA            |
//|   `bars_in_trade` arranca en 0 y suma 1 en cada barra posterior; |
//|   sale cuando `>= hold_max`.                                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpEntryN  = 74;                   // entry_n
input int      InpExitN   = 22;                   // exit_n
input int      InpHoldMax = 114;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double canal_alto = 0.0, canal_bajo = 0.0;
   //--- Ambos canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxCierres(2, InpEntryN, canal_alto);
   bool hay_bajo = MinCierres(2, InpExitN, canal_bajo);

   bool ruptura = hay_alto && cierre > canal_alto;
   bool quiebre = hay_bajo && cierre < canal_bajo;

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      if(quiebre || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }
   else
     {
      if(ruptura)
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
