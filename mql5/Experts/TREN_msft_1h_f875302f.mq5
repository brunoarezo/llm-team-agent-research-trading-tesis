//+------------------------------------------------------------------+
//| TREN_msft_1h_f875302f.mq5                                        |
//| Retroceso en tendencia en la megacap de software: compra el RSI  |
//| bajo en estructura alcista de largo plazo y suelta por RSI alto  |
//| o por plazo.                                                      |
//|                                                                  |
//| EL RSI ES ewm(alpha=1/len_rsi, adjust=False): LA RECURSION SI    |
//|   Arranca en la primera ganancia/perdida de TODA la serie y se   |
//|   arrastra barra a barra. No es el RsiEwm del include (ese es    |
//|   adjust=True) ni iRSI (Wilder con media inicial). Si avg_loss=0 |
//|   el RSI vale 100 siempre, aunque avg_gain tambien sea 0.        |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN DE FUENTES DISTINTAS                      |
//|   `entries` es la condicion cruda (tendencia + RSI bajo), SIN    |
//|   filtrar por si ya hay posicion: puede seguir en True estando   |
//|   dentro. `exits` sale de un bucle con `en_posicion` propio, que  |
//|   NO es `arnes.Abierto()`. Por eso hay 12 barras con entrada y    |
//|   salida crudas a la vez (conflicto, el motor ignora las dos) y  |
//|   el port no "arregla" ese desalineo.                             |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque sin disparar OnTick sobre esa   |
//|   historia. Reconstruir() repasa, en orden cronologico y acotado |
//|   a InpDesde, la recursion del RSI y la maquina de en_posicion.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpLenTendencia = 296;                 // len_tendencia
input int      InpLenRsi       = 7;                   // len_rsi
input double   InpUmbralRsi    = 39.9954790822329;    // umbral_rsi
input double   InpUmbralSalida = 61.89688354944725;   // umbral_salida
input int      InpHoldMax      = 28;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

//--- Estado de la recursion del RSI (ewm adjust=False, alpha=1/len_rsi).
bool     g_iniciado   = false;
double   g_avg_gain   = 0.0;
double   g_avg_loss   = 0.0;
int      g_vistos     = 0;

//--- Estado de la maquina de salida del fuente.
bool     g_en_pos = false;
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

//--- Consume el cierre de la barra `desp` en la recursion del RSI.
//--- Debe llamarse exactamente una vez por barra, de la mas vieja a
//--- la mas nueva.
void ActualizarRsi(const int desp)
  {
   double c_actual = iClose(_Symbol, _Period, desp);
   double c_prev   = iClose(_Symbol, _Period, desp + 1);
   if(c_actual <= 0.0 || c_prev <= 0.0)
      return;

   double delta = c_actual - c_prev;
   double gain  = (delta > 0.0) ?  delta : 0.0;
   double loss  = (delta < 0.0) ? -delta : 0.0;

   double alpha = 1.0 / InpLenRsi;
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

//--- RSI actual segun el estado ya actualizado. Falso si min_periods
//--- (len_rsi) no se alcanzo todavia.
bool RsiActual(double &salida)
  {
   if(g_vistos < InpLenRsi)
      return(false);
   if(g_avg_loss == 0.0)
     {
      salida = 100.0;              // rsi.where(avg_loss != 0, 100.0)
      return(true);
     }
   double rs = g_avg_gain / g_avg_loss;
   salida = 100.0 - (100.0 / (1.0 + rs));
   return(true);
  }

//--- Senal de entrada cruda de la barra `desp`, usando el RSI ya
//--- actualizado para esa misma barra.
bool EntradaCruda(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   double sma = 0.0;
   if(!Media(desp, InpLenTendencia, sma)) return(false);
   bool en_tendencia = (c > sma);

   double rsi = 0.0;
   if(!RsiActual(rsi)) return(false);
   bool retroceso = (rsi < InpUmbralRsi);

   return(en_tendencia && retroceso);
  }

//--- Un paso de la maquina de estados (separada de arnes.Abierto()).
//--- Devuelve verdadero si esa barra emite salida.
bool Paso(const int desp, const bool entrada_cruda)
  {
   if(g_en_pos)
     {
      g_barras++;
      double rsi = 0.0;
      bool salida_por_rsi = RsiActual(rsi) && (rsi > InpUmbralSalida);
      bool salida_por_tiempo = (g_barras >= InpHoldMax);
      if(salida_por_rsi || salida_por_tiempo)
        {
         g_en_pos = false;
         g_barras = 0;
         return(true);
        }
      return(false);
     }

   if(entrada_cruda)
     {
      g_en_pos = true;
      g_barras = 0;
     }
   return(false);
  }

void Reconstruir(void)
  {
   g_iniciado = false;
   g_avg_gain = 0.0;
   g_avg_loss = 0.0;
   g_vistos   = 0;
   g_en_pos   = false;
   g_barras   = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      ActualizarRsi(d);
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

   ActualizarRsi(1);
   bool entrada = EntradaCruda(1);   // cruda: se emite aunque haya posicion
   bool salida  = Paso(1, entrada);

   //--- Conflicto: 12 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
