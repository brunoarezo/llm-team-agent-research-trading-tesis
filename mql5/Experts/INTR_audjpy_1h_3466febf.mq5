//+------------------------------------------------------------------+
//| INTR_audjpy_1h_3466febf.mq5                                      |
//| Sesgo de la apertura de Tokio en el aussie-yen 1h: compra la     |
//| barra de las 00 UTC cuando la sesion americana previa cerro en   |
//| positivo pero sin panico, y suelta tres barras despues.          |
//|                                                                  |
//| LA HORA DE TOKIO ES FIJA, NO ES PARAMETRO                        |
//|   `TOKYO_OPEN_HOUR = 0` en el fuente: Japon no aplica horario de |
//|   verano, asi que la apertura cae siempre en la barra de las 00  |
//|   UTC. Queda como #define, fuera de los inputs, porque el driver |
//|   solo pasa los cuatro best_params.                              |
//|                                                                  |
//| EL RETORNO AMERICANO YA VIENE DESPLAZADO                         |
//|   `log_close.shift(1) - log_close.shift(1 + us_bars)`: se mide   |
//|   entre la barra anterior y las 14 previas a ella, nunca sobre   |
//|   la barra que decide. En el port son los desplazamientos        |
//|   desp+1 y desp+15.                                              |
//|                                                                  |
//| EL UMBRAL DE PANICO ES UN CUANTIL MOVIL DE 5.232 BARRAS          |
//|   `window = pct_window_days * 24 = 5232`, `min_periods = max(20, |
//|   5232 // 5) = 1046`. pandas cuenta OBSERVACIONES no vacias: las |
//|   15 primeras barras no tienen ret_us y no suman. El cuantil es  |
//|   el de numpy con interpolacion lineal. Solo hace falta en las   |
//|   barras de las 00 UTC con retorno positivo, asi que el port lo  |
//|   calcula ahi y no en cada barra.                                |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA DESPLAZADA, SIN MAQUINA DE ESTADOS       |
//|   `exits = entries.shift(hold_bars)`: no depende de si el motor  |
//|   abrio. El port lleva una cola circular de hold_bars casillas   |
//|   que se lee ANTES de escribir la senal de esta barra, y la      |
//|   calienta sobre la historia previa al arranque desplazado del   |
//|   tester, acotada a InpDesde.                                    |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpUsBars        = 14;                 // us_bars
input int      InpHoldBars      = 3;                  // hold_bars
input int      InpPctWindowDays = 218;                // pct_window_days
input double   InpPctThreshold  = 0.92752422011815;   // pct_threshold
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define HORA_TOKIO 0
#define MAX_COLA   64

CTesisArnes arnes;

bool g_cola[MAX_COLA];
int  g_cur = 0;
bool g_caliente = false;

int OnInit()
  {
   for(int k = 0; k < MAX_COLA; k++) g_cola[k] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

int LargoCola(void)
  {
   int n = InpHoldBars;
   if(n < 1) n = 1;
   if(n > MAX_COLA) n = MAX_COLA;
   return(n);
  }

//--- Cuantil de numpy sobre un array YA ordenado, interpolacion lineal.
double CuantilOrdenado(const double &v[], const int n, const double q)
  {
   if(n <= 0) return(0.0);
   if(n == 1) return(v[0]);
   double pos = q * (n - 1);
   int lo = (int)MathFloor(pos);
   if(lo >= n - 1) return(v[n - 1]);
   double frac = pos - lo;
   return(v[lo] + frac * (v[lo + 1] - v[lo]));
  }

//--- ret_us de la barra `desp`.
bool RetornoUs(const int desp, double &salida)
  {
   double a = iClose(_Symbol, _Period, desp + 1);
   double b = iClose(_Symbol, _Period, desp + 1 + InpUsBars);
   if(a <= 0.0 || b <= 0.0) return(false);
   salida = MathLog(a) - MathLog(b);
   return(true);
  }

//+------------------------------------------------------------------+
//| Cuantil movil de ret_us sobre las `window` barras que terminan   |
//| en `desp`, con el min_periods del fuente contado en              |
//| observaciones no vacias.                                         |
//+------------------------------------------------------------------+
bool UmbralPanico(const int desp, double &salida)
  {
   int W = (int)MathMax(InpPctWindowDays * 24, InpUsBars + 2);
   int minp = (int)MathMax(20, W / 5);

   int disponibles = Bars(_Symbol, _Period) - desp;
   if(disponibles <= 0) return(false);
   int M = (int)MathMin(W + InpUsBars + 2, disponibles);

   double c[];
   if(CopyClose(_Symbol, _Period, desp, M, c) != M) return(false);

   //--- ret_us en el indice a vale log(c[a-1]) - log(c[a-1-us_bars]),
   //--- asi que el primer indice con dato es us_bars + 1.
   int aini = (int)MathMax(InpUsBars + 1, M - W);
   int n = M - aini;
   if(n < minp) return(false);

   double v[];
   ArrayResize(v, n);
   for(int k = 0; k < n; k++)
     {
      int a = aini + k;
      double x = c[a - 1], y = c[a - 1 - InpUsBars];
      if(x <= 0.0 || y <= 0.0) return(false);
      v[k] = MathLog(x) - MathLog(y);
     }
   ArraySort(v);
   salida = CuantilOrdenado(v, n, InpPctThreshold);
   return(true);
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);

   MqlDateTime st;
   TimeToStruct(t, st);

   if(st.hour == HORA_TOKIO)
     {
      double ret = 0.0;
      if(RetornoUs(desp, ret) && ret > 0.0)
        {
         double umbral = 0.0;
         if(UmbralPanico(desp, umbral) && ret < umbral)
            entrada = true;
        }
     }

   //--- exits = entries.shift(hold_bars): se lee la casilla de hace
   //--- hold_bars barras ANTES de escribir la de esta.
   int largo = LargoCola();
   salida = g_cola[g_cur];
   g_cola[g_cur] = entrada;
   g_cur = (g_cur + 1) % largo;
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
   Print("INTR_3466febf: calentamiento sobre ", repasadas, " barras previas");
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
