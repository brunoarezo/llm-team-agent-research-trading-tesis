//+------------------------------------------------------------------+
//| CALE_usdchf_1h_7ff02c62.mq5                                      |
//| Prima de calendario por dia de la semana en el dolar-franco:     |
//| compra de la primera barra del martes tras tres barras debiles.  |
//|                                                                  |
//| LA ENTRADA ES LA PRIMERA BARRA DEL DIA dow_entry                 |
//|   `dow == 1 & dow.shift(1) != 1`: la barra anterior no era del   |
//|   mismo dia de la semana. En la primera barra del archivo el     |
//|   shift es NaN, y NaN != 1 es True: cuenta como primera.         |
//|   El retorno previo es `pct_change(ret_n)` en barras, y debe ser |
//|   negativo (estricto).                                           |
//|                                                                  |
//| ENTRADAS CRUDAS, SALIDAS CALCULADAS POR ENTRADA                  |
//|   No hay maquina de estados. Por cada entrada cruda el fuente    |
//|   busca hacia adelante, de i+1 a i+hold_bars, la primera barra   |
//|   con `close > tp_level`; si no la hay, sale en i+hold_bars.     |
//|   El port lleva una cola de objetivos con cuenta de barras.      |
//|                                                                  |
//| EL OBJETIVO SE CONGELA AL ENTRAR Y ES INFINITO SIN ATR           |
//|   `tp_level = entry_close + tp_k * atr[i]`; si el ATR es NaN el  |
//|   objetivo es inf y solo cierra el plazo. Se compara con >.      |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDowEntry  = 1;                     // dow_entry
input int      InpRetN      = 3;                     // ret_n
input int      InpHoldBars  = 9;                     // hold_bars
input double   InpTpK       = 2.4814952684101548;    // tp_k
input int      InpAtrPeriod = 21;                    // atr_period
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

double g_obj[];      // objetivo de cada entrada cruda pendiente
int    g_barras[];   // barras transcurridas desde esa entrada
int    g_n_pend = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int DowDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return((st.day_of_week + 6) % 7);   // lunes 0, como pandas
  }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   //--- Salidas de las entradas pendientes: objetivo o plazo.
   bool salida = false;
   int vivos = 0;
   for(int k = 0; k < g_n_pend; k++)
     {
      g_barras[k]++;
      if(c1 > g_obj[k] || g_barras[k] >= InpHoldBars) { salida = true; continue; }
      g_obj[vivos] = g_obj[k]; g_barras[vivos] = g_barras[k]; vivos++;
     }
   g_n_pend = vivos;

   //--- Entrada cruda: primera barra del dia de entrada tras retorno negativo.
   bool primera = (DowDe(1) == InpDowEntry)
                  && (iTime(_Symbol, _Period, 2) == 0 || DowDe(2) != InpDowEntry);
   bool entrada = false;
   if(primera)
     {
      double c_n = iClose(_Symbol, _Period, 1 + InpRetN);
      if(c_n > 0.0 && (c1 / c_n - 1.0) < 0.0)
         entrada = true;
     }
   if(entrada)
     {
      double atr = 0.0;
      double objetivo = AtrSimple(1, InpAtrPeriod, atr) ? (c1 + InpTpK * atr) : DBL_MAX;
      ArrayResize(g_obj, g_n_pend + 1);
      ArrayResize(g_barras, g_n_pend + 1);
      g_obj[g_n_pend] = objetivo;
      g_barras[g_n_pend] = 0;
      g_n_pend++;
     }

   //--- Conflicto: 0 barras. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
