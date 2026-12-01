//+------------------------------------------------------------------+
//| BREA_gdaxi_2h_205625c1.mq5                                       |
//| Continuacion de ruptura de maximos de N cierres en el DAX 2h con |
//| filtro de tendencia larga y salida por canal opuesto o tiempo.   |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS, LAS SALIDAS SALEN DE LA MAQUINA         |
//|   `entries = breakout_up & above_trend` se devuelve tal cual, sin|
//|   filtrar por estado (3.580 entradas para 838 operaciones). Las  |
//|   salidas si pasan por el bucle con `in_position` y `bars_held`. |
//|   El port emite la entrada cruda y la salida del estado.         |
//|                                                                  |
//| EL BUCLE NO TIENE `else`                                         |
//|   Tras marcar la salida, el mismo `i` vuelve a comprobar la      |
//|   entrada: si la hay, el estado interno se reabre en esa barra.  |
//|   Se replica igual. Conflictos entrada+salida medidos: 0.        |
//|                                                                  |
//| LOS CANALES SON DE CIERRES Y EXCLUYEN LA BARRA QUE DECIDE        |
//|   `close.shift(1).rolling(n)`: ventana de la barra 2 a la n+1.   |
//|   La media de tendencia NO lleva shift: empieza en la barra 1.   |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA BARRA SIGUIENTE A LA ENTRADA            |
//|   `bars_held` arranca en 0 al entrar y suma 1 en cada barra      |
//|   posterior; sale cuando `>= max_hold`.                          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonEntry = 11;                   // don_entry
input int      InpTrendMa  = 110;                  // trend_ma
input int      InpDonExit  = 5;                    // don_exit
input int      InpMaxHold  = 195;                  // max_hold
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

   double max_prev = 0.0, min_prev = 0.0, sma = 0.0;
   //--- Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_max = MaxCierres(2, InpDonEntry, max_prev);
   bool hay_min = MinCierres(2, InpDonExit, min_prev);
   //--- La media la INCLUYE: empieza en la 1.
   bool hay_sma = Media(1, InpTrendMa, sma);

   //--- `entries`, cruda: se emite haya o no posicion.
   bool entrada = hay_max && hay_sma && cierre > max_prev && cierre > sma;
   bool quiebre = hay_min && cierre < min_prev;

   //--- Maquina de estados del fuente, sin `else`.
   bool salida = false;
   if(dentro)
     {
      barras++;
      if(quiebre || barras >= InpMaxHold)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }
   if(!dentro && entrada)
     {
      dentro = true;
      barras = 0;
     }

   //--- Conflicto: 0 barras medidas. La guarda queda por si acaso.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
