//+------------------------------------------------------------------+
//| MOME_ndx_2h_57eea112.mq5                                         |
//| Momentum de persistencia del Nasdaq en 2h con filtro de          |
//| eficiencia de trayectoria (ER de Kaufman).                       |
//|                                                                  |
//| ENTRADAS Y SALIDAS SON MASCARAS CRUDAS, SIN MAQUINA DE ESTADOS   |
//|   6.715 entradas y 15.861 salidas para 1.178 operaciones: el     |
//|   motor ignora las que caen con la posicion en el mismo estado.  |
//|   Conflictos segun el .md: 0 (entrar exige er > er_min y salir   |
//|   er < er_min*er_decay o momentum negativo; son excluyentes).    |
//|   La guarda queda igual.                                         |
//|                                                                  |
//| LA ER SE RELLENA CON CERO, NO CON NaN                            |
//|   `er.fillna(0.0)`: con suma de trayectoria nula la ER vale 0,   |
//|   que dispara la salida por degradacion (0 < umbral) y bloquea   |
//|   la entrada. `valid` la exige notna, y tras el fillna siempre   |
//|   lo es: la validez la marcan close.shift(n_mom) y la SMA.       |
//|                                                                  |
//| LA SUMA DE TRAYECTORIA NECESITA n_er + 1 CIERRES                 |
//|   `close.diff().abs().rolling(n_er).sum()`: n_er diferencias    |
//|   consecutivas terminando en la barra que decide.                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNMom    = 30;                  // n_mom
input int      InpNEr     = 10;                  // n_er
input double   InpErMin   = 0.3341482618516231;  // er_min
input double   InpErDecay = 0.6890105548970963;  // er_decay
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- n_mom + 1 cierres: el actual (ultimo del array), la SMA de n_mom
   //--- y el desplazado n_mom (primero del array).
   int total = InpNMom + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, 1, total, c) != total)
      return;                                   // valid = false
   double cierre    = c[total - 1];
   double close_lag = c[0];
   if(cierre <= 0.0)
      return;
   double suma = 0.0;
   for(int k = 1; k < total; k++) suma += c[k];
   double sma_mom = suma / InpNMom;

   //--- ER de Kaufman sobre n_er barras; fillna(0).
   double er = 0.0;
   int ner = InpNEr + 1;
   double ce[];
   if(CopyClose(_Symbol, _Period, 1, ner, ce) == ner)
     {
      double net  = MathAbs(ce[ner - 1] - ce[0]);
      double path = 0.0;
      for(int k = 1; k < ner; k++) path += MathAbs(ce[k] - ce[k - 1]);
      er = (path > 0.0) ? net / path : 0.0;
     }

   double er_exit = InpErMin * InpErDecay;

   bool entrada = (cierre > close_lag) && (er > InpErMin) && (cierre > sma_mom);
   bool salida  = (cierre < close_lag) || (er < er_exit);

   //--- Conflicto: 0 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
