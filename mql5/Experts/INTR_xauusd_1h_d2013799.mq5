//+------------------------------------------------------------------+
//| INTR_xauusd_1h_d2013799.mq5                                      |
//| Prima overnight del oro sobre la ventana de cierre de Londres:   |
//| compra la barra de las 16 UTC cuando su ATR queda en la parte    |
//| baja de su propia distribucion reciente y el cierre no marca el  |
//| minimo estructural; suelta por parada en ATR o a las 11 barras.  |
//|                                                                  |
//| LA HORA ES FIJA, NO ES PARAMETRO                                 |
//|   `HORA_ENTRADA_UTC = 16` en el fuente, fuera de PARAM_SPACE.    |
//|   Queda como #define porque el driver solo pasa los cinco        |
//|   best_params.                                                   |
//|                                                                  |
//| EL PERCENTIL ES UN RANGO DEL ATR CONTRA SI MISMO                 |
//|   `atr.rolling(290, min_periods=29).apply(_rank_last)` con       |
//|   `lookback = max(ventana_atr * 10, 50)` y `min_periods =        |
//|   max(ventana_atr, 20)`: fraccion de los ATR de la ventana       |
//|   ESTRICTAMENTE menores que el ultimo, contando solo los no      |
//|   vacios. El ATR es media SIMPLE de 29 True Range, nunca iATR.   |
//|   En el arranque de la serie el primer True Range vale high-low  |
//|   (el `.max(axis=1)` de pandas ignora los NaN del cierre         |
//|   previo), asi que el port distingue si la copia llega o no al   |
//|   principio de la serie: sin esa distincion perderia las         |
//|   entradas de las primeras 300 barras.                           |
//|                                                                  |
//| EL MINIMO ESTRUCTURAL INCLUYE LA BARRA QUE DECIDE                |
//|   `low.rolling(18).min()` sin shift, comparado con `close >`     |
//|   estricto.                                                      |
//|                                                                  |
//| LA MAQUINA DE ESTADOS SALE ANTES DE MIRAR LA ENTRADA             |
//|   `exited_this_bar` impide reentrar en la barra de salida, y la  |
//|   parada congela precio y ATR de la entrada:                     |
//|   `close < entry_price - stop_atr * entry_atr`, estricto. El     |
//|   plazo es `bars_held >= hold_bars`. Entradas y salidas nunca    |
//|   coinciden. El estado se calienta sobre la historia anterior al |
//|   arranque desplazado del tester, acotada a InpDesde.            |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpVentanaAtr  = 29;                   // ventana_atr
input double   InpPctVolMax   = 0.34359427927265185;  // pct_vol_max
input int      InpNEstructura = 18;                   // n_estructura
input int      InpHoldBars    = 11;                   // hold_bars
input double   InpStopAtr     = 1.2446621153040658;   // stop_atr
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define HORA_ENTRADA 16

CTesisArnes arnes;

bool   g_dentro   = false;
double g_p_ent    = 0.0;
double g_atr_ent  = 0.0;
int    g_barras   = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| ATR simple de la barra `desp` y su percentil dentro de la        |
//| ventana `lookback` de su propia serie.                           |
//+------------------------------------------------------------------+
bool AtrYPercentil(const int desp, double &atr, double &percentil)
  {
   int V = InpVentanaAtr;
   int lookback = (int)MathMax(V * 10, 50);
   int minp     = (int)MathMax(V, 20);

   int disponibles = Bars(_Symbol, _Period) - desp;
   if(disponibles <= 0) return(false);
   int M = (int)MathMin(lookback + V, disponibles);
   if(M < V) return(false);

   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, M, h) != M) return(false);
   if(CopyLow(_Symbol,   _Period, desp, M, l) != M) return(false);
   if(CopyClose(_Symbol, _Period, desp, M, c) != M) return(false);

   //--- Si la copia alcanza el principio de la serie, el primer True
   //--- Range existe y vale high-low; si no, arranca en el indice 1.
   bool inicio_serie = (M == disponibles);
   int  tr_ini = inicio_serie ? 0 : 1;

   double tr[];
   ArrayResize(tr, M);
   for(int a = tr_ini; a < M; a++)
     {
      if(a == 0) { tr[a] = h[a] - l[a]; continue; }
      double p = c[a - 1];
      tr[a] = MathMax(h[a] - l[a], MathMax(MathAbs(h[a] - p), MathAbs(l[a] - p)));
     }

   //--- atr[a] = media simple de tr[a-V+1..a]; primer indice valido:
   int a_min = tr_ini + V - 1;
   if(M - 1 < a_min) return(false);

   double av[];
   ArrayResize(av, M);
   double suma = 0.0;
   for(int a = tr_ini; a < M; a++)
     {
      suma += tr[a];
      if(a - V >= tr_ini) suma -= tr[a - V];
      av[a] = (a >= a_min) ? (suma / V) : 0.0;
     }

   atr = av[M - 1];

   int ini = (int)MathMax(a_min, M - lookback);
   int n = M - ini;
   if(n < minp) return(false);

   int menores = 0;
   for(int a = ini; a < M; a++)
      if(av[a] < atr) menores++;
   percentil = (double)menores / n;
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   MqlDateTime st;
   TimeToStruct(t, st);

   bool salio_aqui = false;
   if(g_dentro)
     {
      g_barras++;
      double parada = g_p_ent - InpStopAtr * g_atr_ent;
      if(c1 < parada || g_barras >= InpHoldBars)
        {
         salida = true;
         g_dentro = false;
         salio_aqui = true;
        }
     }

   if(!g_dentro && !salio_aqui && st.hour == HORA_ENTRADA)
     {
      double atr = 0.0, pct = 0.0, minimo = 0.0;
      bool hay_pct = AtrYPercentil(desp, atr, pct);
      bool hay_min = MinBajos(desp, InpNEstructura, minimo);
      if(hay_pct && pct <= InpPctVolMax && hay_min && c1 > minimo)
        {
         entrada = true;
         g_dentro = true;
         g_barras = 0;
         g_p_ent  = c1;
         g_atr_ent = atr;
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
   Print("INTR_d2013799: calentamiento sobre ", repasadas, " barras previas");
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
