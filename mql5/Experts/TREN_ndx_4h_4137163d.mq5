//+------------------------------------------------------------------+
//| TREN_ndx_4h_4137163d.mq5                                         |
//| Retroceso en tendencia del Nasdaq-100: compra el RSI bajo con el |
//| cierre sobre la media larga, suelta por RSI alto, perdida de la  |
//| media o plazo.                                                    |
//|                                                                  |
//| EL RSI ES ewm(alpha=1/rsi_len, adjust=False): LA RECURSION SI    |
//|   Arranca en la primera ganancia/perdida de toda la serie. Si    |
//|   avg_gain=avg_loss=0 el RSI vale 0 (no 100: hay una segunda      |
//|   correccion del fuente para ese caso exacto); si solo avg_loss  |
//|   es 0, vale 100.                                                 |
//|                                                                  |
//| ENTRADA Y SALIDA SON LA PROPIA TRANSICION DE ESTADO               |
//|   El fuente construye `entries`/`exits` DENTRO del bucle de       |
//|   `in_position`: solo valen True en la barra en que cambia el    |
//|   estado. Por eso 288 entradas y 288 salidas, calzadas, y 0       |
//|   conflictos en el `.md`.                                         |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   Reconstruir() repasa, en orden cronologico y acotado a         |
//|   InpDesde, la recursion del RSI y la maquina de posicion.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpTrendWindow = 148;                 // trend_window
input int      InpRsiLen      = 8;                   // rsi_len
input double   InpRsiEntry    = 48.84877453588917;   // rsi_entry
input double   InpRsiExit     = 72.41798192729871;   // rsi_exit
input int      InpHoldMax     = 42;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool     g_iniciado = false;
double   g_avg_gain = 0.0;
double   g_avg_loss = 0.0;
int      g_vistos   = 0;

bool     g_dentro = false;
int      g_barras = 0;
datetime g_ultima = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

void ActualizarRsi(const int desp)
  {
   double c_actual = iClose(_Symbol, _Period, desp);
   double c_prev   = iClose(_Symbol, _Period, desp + 1);
   if(c_actual <= 0.0 || c_prev <= 0.0)
      return;

   double delta = c_actual - c_prev;
   double gain  = (delta > 0.0) ?  delta : 0.0;
   double loss  = (delta < 0.0) ? -delta : 0.0;

   double alpha = 1.0 / InpRsiLen;
   if(!g_iniciado)
     {
      g_avg_gain = gain;
      g_avg_loss = loss;
      g_iniciado = true;
     }
   else
     {
      g_avg_gain = alpha * gain + (1.0 - alpha) * g_avg_gain;
      g_avg_loss = alpha * loss + (1.0 - alpha) * g_avg_loss;
     }
   g_vistos++;
  }

//--- RSI con la doble correccion del fuente: 0/0 -> 0, solo avg_loss=0 -> 100.
bool RsiActual(double &salida)
  {
   if(g_vistos < InpRsiLen)
      return(false);
   if(g_avg_gain == 0.0 && g_avg_loss == 0.0)
     {
      salida = 0.0;
      return(true);
     }
   if(g_avg_loss == 0.0)
     {
      salida = 100.0;
      return(true);
     }
   double rs = g_avg_gain / g_avg_loss;
   salida = 100.0 - (100.0 / (1.0 + rs));
   return(true);
  }

//--- Un paso de la maquina de estados sobre la barra `desp`. Entrada y
//--- salida son la propia transicion: ver la cabecera.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return;

   double sma = 0.0;
   bool hay_sma = Media(desp, InpTrendWindow, sma);
   double rsi = 0.0;
   bool hay_rsi = RsiActual(rsi);

   if(g_dentro)
     {
      g_barras++;
      bool exit_rsi    = hay_rsi && (rsi > InpRsiExit);
      bool broke_trend = hay_sma && (c < sma);
      if(exit_rsi || broke_trend || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_dentro = false;
         g_barras = 0;
        }
     }
   else
     {
      bool valido   = hay_sma && hay_rsi;
      bool uptrend  = hay_sma && (c > sma);
      bool pullback = hay_rsi && (rsi < InpRsiEntry);
      if(valido && uptrend && pullback)
        {
         entrada  = true;
         g_dentro = true;
         g_barras = 0;
        }
     }
  }

void Reconstruir(void)
  {
   g_iniciado = false;
   g_avg_gain = 0.0;
   g_avg_loss = 0.0;
   g_vistos   = 0;
   g_dentro   = false;
   g_barras   = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      ActualizarRsi(d);
      bool e = false, s = false;
      EvaluarBarra(d, e, s);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   ActualizarRsi(1);
   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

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
