//+------------------------------------------------------------------+
//| CARR_usdcad_4h_7feb610b.mq5                                      |
//| Carry del diferencial de tipos usdcad: compra del retroceso del  |
//| RSI dentro de una tendencia alcista de medio plazo.              |
//|                                                                  |
//| EL RSI DE ESTE PORT NO ES EL DE TesisIndicadores.mqh             |
//|   El fuente llama ewm(adjust=False), es decir la recursion       |
//|   y = a*x + (1-a)*y, NO el cociente de sumas de RsiEwm (que es   |
//|   adjust=True). Se escribe una recursion propia, con rs infinito |
//|   (avg_loss==0) devolviendo SIEMPRE 100, incluso con avg_gain=0: |
//|   asi lo fija `rsi.where(avg_loss != 0.0, 100.0)`.               |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS; LA SALIDA LLEVA MAQUINA DE ESTADOS      |
//|   El fuente devuelve `entries & ~exits`, pero `entries` es la    |
//|   mascara cruda (uptrend & pullback) y el conflicto nunca ocurre |
//|   (conteo 0 en el .md): no hace falta filtrarla aparte. La       |
//|   maquina de estados interna solo decide CUANDO sale (rsi>55,    |
//|   tendencia rota o hold_max), igual que el bucle de Python.      |
//|                                                                  |
//| LA RECURSION DEL RSI LLEVA ESTADO: HACE FALTA Calentar()         |
//|   avg_gain/avg_loss y el "en posicion" dependen de toda la       |
//|   historia desde InpDesde. Sin calentamiento, el arranque        |
//|   desplazado del tester perderia las primeras barras.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaRapida  = 34;                  // ma_rapida
input int      InpMaLenta   = 116;                 // ma_lenta
input int      InpRsiN      = 13;                  // rsi_n
input double   InpRsiUmbral = 44.21103941915636;   // rsi_umbral
input int      InpHoldMax   = 25;                  // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

//--- estado de la recursion del RSI (ewm adjust=False)
double g_close_prev;
bool   g_close_prev_valido = false;
double g_avg_gain = 0.0;
double g_avg_loss = 0.0;
int    g_rsi_count = 0;
double g_rsi_hist[4];   // [0]=actual,[1]=shift1,[2]=shift2,[3]=shift3

//--- estado de la posicion simulada (independiente del arnes)
bool g_en_posicion = false;
int  g_bars_held   = 0;
bool g_caliente     = false;

int OnInit()
  {
   g_rsi_hist[0] = TESIS_VACIO; g_rsi_hist[1] = TESIS_VACIO;
   g_rsi_hist[2] = TESIS_VACIO; g_rsi_hist[3] = TESIS_VACIO;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Actualiza la recursion del RSI con el cierre actual, EN ORDEN
//--- CRONOLOGICO (se llama una sola vez por barra, de la mas vieja a
//--- la mas nueva). Empuja el resultado al ring de 4 valores.
void ActualizarRsi(const double close_actual)
  {
   double rsi_val = TESIS_VACIO;
   if(g_close_prev_valido)
     {
      double delta = close_actual - g_close_prev;
      double gain  = (delta > 0.0) ?  delta : 0.0;
      double loss  = (delta < 0.0) ? -delta : 0.0;
      double alpha = 1.0 / InpRsiN;
      if(g_rsi_count == 0)
        {
         g_avg_gain = gain;
         g_avg_loss = loss;
        }
      else
        {
         g_avg_gain = alpha * gain + (1.0 - alpha) * g_avg_gain;
         g_avg_loss = alpha * loss + (1.0 - alpha) * g_avg_loss;
        }
      g_rsi_count++;
      if(g_rsi_count >= InpRsiN)
        {
         if(g_avg_loss == 0.0)
            rsi_val = 100.0;              // rsi.where(avg_loss!=0, 100.0)
         else
           {
            double rs = g_avg_gain / g_avg_loss;
            rsi_val = 100.0 - (100.0 / (1.0 + rs));
           }
        }
     }
   g_close_prev        = close_actual;
   g_close_prev_valido = true;

   g_rsi_hist[3] = g_rsi_hist[2];
   g_rsi_hist[2] = g_rsi_hist[1];
   g_rsi_hist[1] = g_rsi_hist[0];
   g_rsi_hist[0] = rsi_val;
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   ActualizarRsi(c1);

   double sma_r = 0.0, sma_l = 0.0;
   bool hay_r = Media(desp, InpMaRapida, sma_r);
   bool hay_l = Media(desp, InpMaLenta,  sma_l);

   bool uptrend = hay_l && hay_r && (c1 > sma_l) && (sma_r > sma_l);

   double rsi0 = g_rsi_hist[0], rsi1 = g_rsi_hist[1];
   double rsi2 = g_rsi_hist[2], rsi3 = g_rsi_hist[3];

   bool rsi_below = !EsVacio(rsi0) && (rsi0 < InpRsiUmbral);
   bool rsi_above_prev3 = (!EsVacio(rsi1) && rsi1 >= InpRsiUmbral)
                       || (!EsVacio(rsi2) && rsi2 >= InpRsiUmbral)
                       || (!EsVacio(rsi3) && rsi3 >= InpRsiUmbral);
   bool pullback_trigger = rsi_below && rsi_above_prev3;

   bool raw_entry = uptrend && pullback_trigger;
   entrada = raw_entry;

   if(g_en_posicion)
     {
      g_bars_held++;
      bool rsi_exit   = !EsVacio(rsi0) && (rsi0 > 55.0);
      bool trend_exit = hay_l && (c1 < sma_l);
      bool time_exit  = g_bars_held >= InpHoldMax;
      if(rsi_exit || trend_exit || time_exit)
        {
         salida = true;
         g_en_posicion = false;
         g_bars_held = 0;
        }
     }
   else
     {
      if(raw_entry)
        {
         g_en_posicion = true;
         g_bars_held = 0;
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
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("CARR_7feb610b: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
         g_en_posicion, ")");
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
   if(!Procesar(1, entrada, salida))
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
