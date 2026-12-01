//+------------------------------------------------------------------+
//| CALE_audusd_4h_8fd5e424.mq5                                      |
//| Prima de reversion del cierre extremo del viernes en el dolar    |
//| australiano 4h: compra la ultima barra del viernes cuando la     |
//| semana viene en negativo y el cierre queda en la parte baja del  |
//| rango de 49 barras; suelta al romper el maximo de 8 barras o a   |
//| las 2 barras.                                                    |
//|                                                                  |
//| "ULTIMA BARRA DEL DIA" MIRA LA BARRA SIGUIENTE                   |
//|   `day.where(mask).shift(-1)`: una barra es la ultima de su      |
//|   jornada si la barra POSTERIOR ya no es del mismo dia marcado.  |
//|   El port lee la marca de tiempo de la barra 0, la que se esta   |
//|   formando, porque en la apertura ya existe; de su PRECIO no se  |
//|   lee nada. dayofweek de pandas cuenta lunes 0 y el day_of_week  |
//|   de MQL5 cuenta domingo 0, de ahi el (d+6)%7. Con hora_barra=1  |
//|   la jornada marcada es el viernes (4); con 0 seria el jueves.   |
//|                                                                  |
//| LOS TRES ROLLING INCLUYEN LA BARRA QUE DECIDE                    |
//|   `high.rolling(49).max()`, `low.rolling(49).min()` y            |
//|   `high.rolling(8).max()` se copian desde el propio              |
//|   desplazamiento, no desde el siguiente. Un rango de 49 barras   |
//|   igual a cero deja la posicion del cierre en NaN y no hay       |
//|   senal.                                                         |
//|                                                                  |
//| LA SALIDA SE DECIDE POR CADA SENAL DE ENTRADA, ABRA O NO         |
//|   El fuente recorre `np.flatnonzero(entries)` y marca una salida |
//|   por cada candidata, sin mirar si el motor llego a abrir. El    |
//|   port lleva una lista de barridos pendientes: cada uno congela  |
//|   el maximo de 8 barras de SU barra de entrada y dispara en la   |
//|   primera de las 2 siguientes cuyo cierre lo supere, o en la     |
//|   segunda si ninguna lo hace.                                    |
//|                                                                  |
//| EL ESTADO SE CALIENTA: el tester adelanta el arranque y no       |
//|   dispara OnTick sobre la historia previa, asi que un barrido    |
//|   abierto en esas barras se perderia. Calentar() la repasa sin   |
//|   operar, acotada a InpDesde.                                    |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpMMomentum = 8;                    // m_momentum
input int      InpNRange    = 49;                   // n_range
input double   InpQuartil   = 0.42057851549057934;  // quartil
input int      InpHoldBars  = 2;                    // hold_bars
input int      InpHoraBarra = 1;                    // hora_barra
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_BARRIDOS 64

CTesisArnes arnes;

double g_nivel[MAX_BARRIDOS];
bool   g_hay_nivel[MAX_BARRIDOS];
int    g_edad[MAX_BARRIDOS];
int    g_nb = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

int DowDe(const datetime t)
  {
   MqlDateTime st;
   TimeToStruct(t, st);
   return((st.day_of_week + 6) % 7);   // lunes 0, como pandas
  }

//--- Ultima barra de la jornada marcada (viernes con hora_barra=1).
bool UltimaDeLaJornada(const int desp)
  {
   int objetivo = (InpHoraBarra == 1) ? 4 : 3;
   datetime ta = iTime(_Symbol, _Period, desp);
   if(ta == 0) return(false);
   if(DowDe(ta) != objetivo) return(false);

   datetime tb = iTime(_Symbol, _Period, desp - 1);
   if(tb == 0) return(true);           // sin barra siguiente: NaT distinto de la fecha
   if(DowDe(tb) != objetivo) return(true);
   return(DiaDe(ta) != DiaDe(tb));
  }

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

void Empujar(const bool hay_nivel, const double nivel)
  {
   if(g_nb >= MAX_BARRIDOS) return;
   g_hay_nivel[g_nb] = hay_nivel;
   g_nivel[g_nb]     = nivel;
   g_edad[g_nb]      = 0;
   g_nb++;
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_nb - 1; j++)
     {
      g_hay_nivel[j] = g_hay_nivel[j + 1];
      g_nivel[j]     = g_nivel[j + 1];
      g_edad[j]      = g_edad[j + 1];
     }
   g_nb--;
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   //--- Barridos pendientes: se evaluan ANTES de sumar el de esta barra,
   //--- porque el fuente recorre j desde i+1.
   for(int k = g_nb - 1; k >= 0; k--)
     {
      g_edad[k]++;
      bool fuego = (g_hay_nivel[k] && c1 > g_nivel[k]) || (g_edad[k] >= InpHoldBars);
      if(fuego)
        {
         salida = true;
         Quitar(k);
        }
     }

   //--- Entrada cruda.
   if(UltimaDeLaJornada(desp))
     {
      double hi = 0.0, lo = 0.0;
      double c_m = iClose(_Symbol, _Period, desp + InpMMomentum);
      bool hay_rango = MaxAltos(desp, InpNRange, hi) && MinBajos(desp, InpNRange, lo);
      double rango = hi - lo;

      bool momento_negativo = (c_m > 0.0) && ((c1 / c_m - 1.0) < 0.0);
      bool cierre_bajo = hay_rango && (rango != 0.0)
                         && (((c1 - lo) / rango) <= InpQuartil);

      if(momento_negativo && cierre_bajo)
        {
         entrada = true;
         double hm = 0.0;
         bool hay_hm = MaxAltos(desp, InpMMomentum, hm);
         Empujar(hay_hm, hm);
        }
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CALE_8fd5e424: calentamiento sobre ", repasadas, " barras previas (",
         g_nb, " barridos abiertos)");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
