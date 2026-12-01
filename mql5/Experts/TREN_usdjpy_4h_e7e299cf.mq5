//+------------------------------------------------------------------+
//| TREN_usdjpy_4h_e7e299cf.mq5                                      |
//| Ruptura de maximos en usdjpy con el orden de dos medias ewm a    |
//| favor y la media lenta con pendiente positiva; suelta por cruce  |
//| de las medias o trailing de ATR sobre el maximo desde la        |
//| entrada.                                                          |
//|                                                                  |
//| LAS DOS MEDIAS Y EL ATR SON ewm(..., adjust=False) POR SPAN      |
//|   `close.ewm(span=n, adjust=False)`: alpha = 2/(n+1), no         |
//|   1/n. El ATR usa `span=14` fijo, TAMBIEN por span (alpha=2/15), |
//|   no el alpha=1/14 de Wilder de otros ports. Las tres se          |
//|   siembran con el primer valor de toda la serie y valen desde    |
//|   la barra 0: sin min_periods.                                    |
//|                                                                  |
//| LA PENDIENTE COMPARA LA MEDIA LENTA CONTRA SU PROPIO VALOR        |
//| slope_n BARRAS ATRAS (NO el precio desplazado)                   |
//|   Como la media es recursiva no hay ventana que repetir: se       |
//|   guarda un FIFO de las ultimas slope_n medias lentas y se lee    |
//|   la mas vieja.                                                   |
//|                                                                  |
//| EL CANAL DE RUPTURA ES SOBRE HIGH Y VA DESPLAZADO                 |
//|   `high.shift(1).rolling(breakout_n).max()`.                     |
//|                                                                  |
//| ENTRIES ES CRUDA; LA SALIDA SALE DE LA MAQUINA DE ESTADOS         |
//|   `entries` se devuelve sin filtrar por posicion (0 conflictos   |
//|   medidos, pero la guarda queda igual por regla). El bucle no    |
//|   reentra en la misma barra en que sale (if/elif).                 |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE,       |
//| ACOTADO A InpDesde.                                               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpBreakoutN = 15;                   // breakout_n
input int      InpEmaFast   = 7;                    // ema_fast
input int      InpEmaSlow   = 89;                   // ema_slow
input int      InpSlopeN    = 28;                   // slope_n
input double   InpAtrMult   = 2.1173563455534814;   // atr_mult
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_SPAN 14

CTesisArnes arnes;

//--- Estado de las tres recursiones ewm(span, adjust=False).
bool   g_iniciado = false;
double g_ema_fast = 0.0;
double g_ema_slow = 0.0;
double g_atr       = 0.0;

//--- FIFO de las ultimas InpSlopeN medias lentas para la pendiente.
double g_hist_slow[];
int    g_hist_n = 0;    // cuantas hay cargadas (tope InpSlopeN)

//--- Estado de la maquina de salida, separada de arnes.Abierto().
bool     g_dentro     = false;
double   g_max_desde  = 0.0;
datetime g_ultima     = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   //--- CORREGIDO: EmpujarHistSlow mete la media de ESTA barra antes de que
   //--- PendienteSlow lea el indice 0, asi que con un FIFO de tamano
   //--- InpSlopeN el indice 0 queda a (InpSlopeN - 1) barras, no a
   //--- InpSlopeN. Hace falta una posicion mas para que el shift(slope_n)
   //--- de pandas quede exacto.
   ArrayResize(g_hist_slow, MathMax(1, InpSlopeN + 1));
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- Empuja una media lenta nueva al FIFO (indice 0 = la mas vieja).
void EmpujarHistSlow(const double v)
  {
   int tope = ArraySize(g_hist_slow);
   for(int k = 0; k < tope - 1; k++)
      g_hist_slow[k] = g_hist_slow[k + 1];
   g_hist_slow[tope - 1] = v;
   if(g_hist_n < tope) g_hist_n++;
  }

//--- Consume el cierre/TR de la barra `desp` en las tres recursiones.
//--- Debe llamarse una vez por barra, de la mas vieja a la mas nueva,
//--- y ANTES de leer g_ema_fast/g_ema_slow/g_atr para esa barra.
void ActualizarIndicadores(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   if(c <= 0.0 || h <= 0.0 || l <= 0.0) return;

   double c_prev = iClose(_Symbol, _Period, desp + 1);
   double tr = (c_prev > 0.0)
               ? MathMax(h - l, MathMax(MathAbs(h - c_prev), MathAbs(l - c_prev)))
               : (h - l);

   double alpha_f = 2.0 / (InpEmaFast + 1.0);
   double alpha_s = 2.0 / (InpEmaSlow + 1.0);
   double alpha_a = 2.0 / (ATR_SPAN  + 1.0);

   if(!g_iniciado)
     {
      g_ema_fast = c;
      g_ema_slow = c;
      g_atr      = tr;
      g_iniciado = true;
     }
   else
     {
      g_ema_fast = alpha_f * c  + (1.0 - alpha_f) * g_ema_fast;
      g_ema_slow = alpha_s * c  + (1.0 - alpha_s) * g_ema_slow;
      g_atr      = alpha_a * tr + (1.0 - alpha_a) * g_atr;
     }
   //--- La pendiente lee el FIFO con la media lenta de ESTA barra ya
   //--- actualizada ANTES de empujarla (slope_n barras atras).
   EmpujarHistSlow(g_ema_slow);
  }

bool PendienteSlow(double &salida)
  {
   int tope = ArraySize(g_hist_slow);
   if(g_hist_n < tope) return(false);
   salida = g_ema_slow - g_hist_slow[0];
   return(true);
  }

//--- Senal de entrada cruda de la barra `desp`, con los indicadores
//--- ya actualizados para esa misma barra.
bool EntradaCruda(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   double canal = 0.0;
   if(!MaxAltos(desp + 1, InpBreakoutN, canal)) return(false);
   bool breakout = (c > canal);

   bool ema_order = (g_ema_fast > g_ema_slow);

   double pendiente = 0.0;
   if(!PendienteSlow(pendiente)) return(false);
   bool slope_positive = (pendiente > 0.0);

   return(breakout && ema_order && slope_positive);
  }

//--- Un paso de la maquina de salida (if/elif: no reentra en la
//--- barra en que sale). Devuelve verdadero si sale.
bool Paso(const int desp, const bool entrada_cruda)
  {
   if(g_dentro)
     {
      double c = iClose(_Symbol, _Period, desp);
      if(c > g_max_desde) g_max_desde = c;

      double trailing = g_max_desde - InpAtrMult * g_atr;
      bool stop_hit  = (c < trailing);
      bool cross_hit = (g_ema_fast < g_ema_slow);

      if(stop_hit || cross_hit)
        {
         g_dentro = false;
         return(true);
        }
      return(false);
     }

   if(entrada_cruda)
     {
      g_dentro    = true;
      g_max_desde = iClose(_Symbol, _Period, desp);
     }
   return(false);
  }

void Reconstruir(void)
  {
   g_iniciado = false;
   g_ema_fast = 0.0;
   g_ema_slow = 0.0;
   g_atr      = 0.0;
   g_hist_n   = 0;
   ArrayInitialize(g_hist_slow, 0.0);
   g_dentro   = false;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      ActualizarIndicadores(d);
      bool e = EntradaCruda(d);
      Paso(d, e);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   ActualizarIndicadores(1);
   bool entrada = EntradaCruda(1);   // cruda: se emite aunque haya posicion
   bool salida  = Paso(1, entrada);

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
