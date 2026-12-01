//+------------------------------------------------------------------+
//| CARR_usdchf_1h_2e2a9eda.mq5                                      |
//| Carry del tramo con triple swap en usdchf 1h: compra la barra    |
//| hora_entrada del miercoles si el rango de la barra anterior no   |
//| fue extremo, y suelta a las hold_bars barras o al stop de        |
//| perdida acumulada en ATR.                                        |
//|                                                                  |
//| EL FILTRO DE RANGO VA UNA BARRA ATRAS Y EL STOP NO               |
//|   ratio_rango = tr.shift(1) / atr.shift(1), las dos desplazadas, |
//|   pero atr_at_entry es atr[i] SIN desplazar: el stop usa el ATR  |
//|   de la propia barra de senal. El port calcula las dos versiones |
//|   por separado para no mezclarlas.                               |
//|                                                                  |
//| EL ATR ES DE MEDIA SIMPLE, NUNCA iATR (seria Wilder).            |
//|   Con atr_prev en cero el cociente es infinito o NaN y las dos   |
//|   comparaciones contra mult_rango son falsas: el port descarta   |
//|   ese caso sin entrar.                                           |
//|                                                                  |
//| LAS SALIDAS SE EMITEN POR SENAL, NO POR POSICION                 |
//|   El fuente recorre flatnonzero(entries) y marca una salida por  |
//|   cada entrada, abra o no el motor. El port lleva una lista de   |
//|   barridos, cada uno con SU precio de entrada (el cierre de la   |
//|   barra de senal, no el llenado del arnes) y SU ATR congelado.   |
//|   Con atr_at_entry no finito o <= 0 el stop queda desactivado y  |
//|   solo hay salida por plazo.                                     |
//|                                                                  |
//| EL ESTADO SE CALIENTA sobre la historia anterior al arranque     |
//|   desplazado del tester, acotada a InpDesde y sin operar.        |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada = 0;                   // hora_entrada
input double   InpMultRango   = 2.1186299675302283;  // mult_rango
input int      InpHoldBars    = 3;                   // hold_bars
input double   InpSlAtr       = 3.38501541897249;    // sl_atr
input int      InpAtrPeriod   = 24;                  // atr_period
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_BARRIDOS 64

CTesisArnes arnes;

double g_precio[MAX_BARRIDOS];
double g_atr[MAX_BARRIDOS];
int    g_edad[MAX_BARRIDOS];
int    g_nb = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

void Empujar(const double precio, const double atr)
  {
   if(g_nb >= MAX_BARRIDOS) return;
   g_precio[g_nb] = precio;
   g_atr[g_nb]    = atr;
   g_edad[g_nb]   = 0;
   g_nb++;
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_nb - 1; j++)
     {
      g_precio[j] = g_precio[j + 1];
      g_atr[j]    = g_atr[j + 1];
      g_edad[j]   = g_edad[j + 1];
     }
   g_nb--;
  }

//--- ATR de media SIMPLE de `n` barras terminando en `desp`, y de propina
//--- el True Range de esa misma barra `desp`.
bool AtrYTr(const int desp, const int n, double &atr, double &tr_ultimo)
  {
   if(n < 1) return(false);
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0, ultimo = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      ultimo = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
      suma += ultimo;
     }
   atr = suma / n;
   tr_ultimo = ultimo;
   return(true);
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
      double perdida = g_precio[k] - c1;
      bool stop = (g_atr[k] > 0.0) && (perdida > InpSlAtr * g_atr[k]);
      if(stop || g_edad[k] >= InpHoldBars)
        {
         salida = true;
         Quitar(k);
        }
     }

   //--- Entrada cruda.
   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.day_of_week != 3 || st.hour != InpHoraEntrada)   // miercoles: pandas 2
      return(true);

   double atr_prev = 0.0, tr_prev = 0.0;
   if(!AtrYTr(desp + 1, InpAtrPeriod, atr_prev, tr_prev))
      return(true);                          // atr_prev o tr_prev NaN
   if(atr_prev <= 0.0)
      return(true);                          // inf o NaN: la comparacion es falsa
   if(!((tr_prev / atr_prev) < InpMultRango))
      return(true);

   //--- atr[i] SIN desplazar: el del stop.
   double atr_entrada = 0.0, tr_hoy = 0.0;
   if(!AtrYTr(desp, InpAtrPeriod, atr_entrada, tr_hoy) || atr_entrada <= 0.0)
      atr_entrada = 0.0;                     // stop desactivado, solo plazo

   entrada = true;
   Empujar(c1, atr_entrada);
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
   Print("CARR_2e2a9eda: calentamiento sobre ", repasadas, " barras previas (",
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
