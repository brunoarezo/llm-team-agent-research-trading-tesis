//+------------------------------------------------------------------+
//| INTR_ndx_2h_ff38e78f.mq5                                         |
//| Prima de la apertura americana en el Nasdaq 2h: compra el tramo  |
//| de las 13-15 UTC de los dias posteriores a una jornada de caida  |
//| fuerte, medida contra el ATR diario; suelta al tocar el objetivo |
//| en ATR de barra o a las 4 barras.                                |
//|                                                                  |
//| LA CAIDA ES DIARIA Y VA DESPLAZADA UNA JORNADA                   |
//|   El fuente reconstruye el OHLC diario agrupando por             |
//|   `index.normalize()`, calcula ATR(10) de media SIMPLE sobre el  |
//|   True Range diario y el retorno diario, y desplaza los dos un   |
//|   dia antes de propagarlos a las barras intradia. Por eso el     |
//|   port reconstruye las jornadas CERRADAS hacia atras y descarta  |
//|   el grupo de la jornada en curso: hacen falta once, de d-1 a    |
//|   d-11 (la de d-11 solo aporta su cierre, para el primer TR).    |
//|                                                                  |
//| LA NORMALIZACION MEZCLA DIARIO E INTRADIA                        |
//|   `ret_prevday * close.shift(1) / atr_daily_prevday`: el retorno |
//|   y el ATR son de la jornada anterior, pero `close.shift(1)` es  |
//|   el cierre de la BARRA anterior de 2h, asi que el cociente      |
//|   cambia dentro del dia. Un ATR diario de cero se convierte en   |
//|   NaN y no hay senal.                                            |
//|                                                                  |
//| LA VENTANA HORARIA ES between(13, 15), AMBOS INCLUIDOS           |
//|   Con barras de 2h alineadas a horas pares solo cae dentro la    |
//|   de las 14; se porta el rango completo igual, no la hora suelta.|
//|                                                                  |
//| EL OBJETIVO USA EL ATR DE LA BARRA DE ENTRADA, CONGELADO         |
//|   `tp_level = close[i] + tp_atr * atr_bar[i]`, con atr_bar de    |
//|   media SIMPLE de 10 barras de 2h (nunca iATR). Sin ATR valido o |
//|   con ATR cero el fuente sale por tiempo. Las salidas se marcan  |
//|   por SENAL de entrada, no por posicion, asi que el port lleva   |
//|   una lista de barridos y la calienta sobre la historia previa   |
//|   al arranque desplazado del tester, acotada a InpDesde.         |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input double   InpUmbralRet = 0.9199367447810229;  // umbral_ret
input int      InpAtrN      = 10;                  // atr_n
input int      InpHoldBars  = 4;                   // hold_bars
input double   InpTpAtr     = 0.735487148762625;   // tp_atr
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define HORA_MIN         13
#define HORA_MAX         15
#define MAX_BARRAS_ATRAS 600
#define MAX_DIAS         600
#define MAX_BARRIDOS     64

CTesisArnes arnes;

double g_tp[MAX_BARRIDOS];
bool   g_hay_tp[MAX_BARRIDOS];
int    g_edad[MAX_BARRIDOS];
int    g_nb = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//--- ATR de media SIMPLE de barras, terminando en `desp`.
bool AtrBarra(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

//+------------------------------------------------------------------+
//| ATR diario y retorno diario de la jornada ANTERIOR a la de       |
//| `desp`, reconstruidos desde las barras intradia ya cerradas.     |
//+------------------------------------------------------------------+
bool DiarioPrevio(const int desp, double &atr_prev, double &ret_prev)
  {
   datetime t_hoy = iTime(_Symbol, _Period, desp);
   if(t_hoy == 0) return(false);
   datetime dia_hoy = DiaDe(t_hoy);

   int total = Bars(_Symbol, _Period);
   int disponibles = total - (desp + 1);
   if(disponibles <= 0) return(false);
   int K = (int)MathMin(MAX_BARRAS_ATRAS, disponibles);

   double h[], l[], c[];
   datetime tm[];
   if(CopyHigh(_Symbol,  _Period, desp + 1, K, h)  != K) return(false);
   if(CopyLow(_Symbol,   _Period, desp + 1, K, l)  != K) return(false);
   if(CopyClose(_Symbol, _Period, desp + 1, K, c)  != K) return(false);
   if(CopyTime(_Symbol,  _Period, desp + 1, K, tm) != K) return(false);

   //--- De la barra mas nueva a la mas vieja: la primera de cada grupo
   //--- es la ULTIMA de esa jornada y aporta el cierre diario.
   double dh[MAX_DIAS], dl[MAX_DIAS], dc[MAX_DIAS];
   datetime dd[MAX_DIAS];
   int nd = 0;
   datetime dia_actual = 0;

   for(int a = K - 1; a >= 0; a--)
     {
      datetime d = DiaDe(tm[a]);
      if(nd == 0 || d != dia_actual)
        {
         if(nd >= MAX_DIAS) break;
         dia_actual = d;
         dd[nd] = d;
         dh[nd] = h[a];
         dl[nd] = l[a];
         dc[nd] = c[a];
         nd++;
        }
      else
        {
         if(h[a] > dh[nd - 1]) dh[nd - 1] = h[a];
         if(l[a] < dl[nd - 1]) dl[nd - 1] = l[a];
        }
     }
   if(K < disponibles && nd > 0) nd--;    // la mas vieja puede venir partida

   //--- El grupo de la jornada en curso, si lo hay, no cuenta.
   int base = 0;
   if(nd > 0 && dd[0] == dia_hoy) base = 1;

   if(nd - base < InpAtrN + 1) return(false);

   double suma = 0.0;
   for(int j = 0; j < InpAtrN; j++)
     {
      int k = base + j;
      double p = dc[k + 1];
      suma += MathMax(dh[k] - dl[k],
                      MathMax(MathAbs(dh[k] - p), MathAbs(dl[k] - p)));
     }
   atr_prev = suma / InpAtrN;
   if(atr_prev == 0.0) return(false);     // replace(0, nan)

   if(dc[base + 1] == 0.0) return(false);
   ret_prev = dc[base] / dc[base + 1] - 1.0;
   return(true);
  }

void Empujar(const bool hay_tp, const double tp)
  {
   if(g_nb >= MAX_BARRIDOS) return;
   g_hay_tp[g_nb] = hay_tp;
   g_tp[g_nb]     = tp;
   g_edad[g_nb]   = 0;
   g_nb++;
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_nb - 1; j++)
     {
      g_hay_tp[j] = g_hay_tp[j + 1];
      g_tp[j]     = g_tp[j + 1];
      g_edad[j]   = g_edad[j + 1];
     }
   g_nb--;
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   //--- Barridos pendientes primero: el fuente recorre j desde i+1.
   for(int k = g_nb - 1; k >= 0; k--)
     {
      g_edad[k]++;
      bool fuego = (g_hay_tp[k] && c1 >= g_tp[k]) || (g_edad[k] >= InpHoldBars);
      if(fuego)
        {
         salida = true;
         Quitar(k);
        }
     }

   MqlDateTime st;
   TimeToStruct(t, st);

   if(st.hour >= HORA_MIN && st.hour <= HORA_MAX)
     {
      double atr_dia = 0.0, ret_dia = 0.0;
      double c_prev = iClose(_Symbol, _Period, desp + 1);
      if(c_prev > 0.0 && DiarioPrevio(desp, atr_dia, ret_dia))
        {
         double ret_norm = ret_dia * c_prev / atr_dia;
         if(ret_norm < -InpUmbralRet)
           {
            entrada = true;
            double atr_barra = 0.0;
            bool hay_atr = AtrBarra(desp, InpAtrN, atr_barra) && (atr_barra > 0.0);
            Empujar(hay_atr, hay_atr ? (c1 + InpTpAtr * atr_barra) : 0.0);
           }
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
   Print("INTR_ff38e78f: calentamiento sobre ", repasadas, " barras previas (",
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
