//+------------------------------------------------------------------+
//| TREN_sp500_4h_0a2c086e.mq5                                       |
//| Compra del retroceso del sp500 en 4h: entra cuando el RSI cruza  |
//| al alza su umbral bajo con el precio sobre la media larga, y     |
//| suelta al perder la media, al pasarse de RSI alto o por plazo.   |
//|                                                                  |
//| ESTE RSI ES adjust=False: LA RECURSION INGENUA, NO EL DE LA      |
//| LIBRERIA                                                         |
//|   `gain.ewm(alpha=1/n, min_periods=n, adjust=False).mean()` es   |
//|   y_t = (1-a)*y_(t-1) + a*x_t, arrancando en la PRIMERA          |
//|   observacion valida. `RsiEwm` de TesisIndicadores.mqh usa       |
//|   adjust=True (cociente de dos sumas ponderadas), que es otra    |
//|   funcion: aqui NO se puede usar, ni tampoco iRSI (Wilder).      |
//|   Por eso el RSI vive como estado del EA y no se recalcula.      |
//|                                                                  |
//|   `close.diff()` deja NaN en la primera barra: esa barra no es   |
//|   observacion, no arranca la recursion y no cuenta para el       |
//|   min_periods. El RSI aparece en la observacion n-esima.         |
//|                                                                  |
//| LOS DOS CASOS LIMITE DEL RSI, EN EL ORDEN DEL FUENTE             |
//|   `rsi.where(avg_loss != 0, 100)` y despues                      |
//|   `rsi.where(~(avg_gain == 0), 0)`: si las DOS medias son cero   |
//|   gana la segunda y el RSI vale 0, no 100. Se comprueba primero  |
//|   avg_gain == 0 para respetarlo.                                 |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 1 VEZ                        |
//|   El bucle del fuente NO usa if/else: tras marcar la salida      |
//|   vuelve a mirar la entrada en la misma barra. Ademas `entries`  |
//|   que devuelve es la serie CRUDA (402 senales para 250           |
//|   operaciones), asi que la guarda de conflicto es obligatoria.   |
//|   En esa barra el motor no abre ni cierra, pero la maquina de    |
//|   estados interna SI se reinicia: queda a proposito desalineada  |
//|   del arnes, tal cual hace VectorBT con la serie ya calculada.   |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick; el RSI recursivo y el contador de barras arrancarian   |
//|   en falso. Calentar() repasa [InpDesde, barra 1) sin operar.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaSlow  = 174;                 // ma_slow
input int      InpRsiN    = 7;                   // rsi_n
input double   InpRsiLow  = 38.37076040091914;   // rsi_low
input double   InpRsiHigh = 66.14341752687814;   // rsi_high
input int      InpHoldMax = 33;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

//--- Estado del RSI recursivo (adjust=False) y de la maquina de estados.
double g_media_gan = 0.0;
double g_media_per = 0.0;
int    g_obs       = 0;                // observaciones no-NaN acumuladas
double g_rsi_prev  = TESIS_VACIO;      // rsi.shift(1)

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de los InpMaSlow cierres que terminan en `desp`.
bool MediaLarga(const int desp, double &salida)
  {
   salida = 0.0;
   if(InpMaSlow < 1)
      return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, InpMaSlow, c) != InpMaSlow)
      return(false);
   double s = 0.0;
   for(int k = 0; k < InpMaSlow; k++)
      s += c[k];
   salida = s / InpMaSlow;
   return(true);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
//--- Avanza el RSI recursivo, asi que se llama UNA sola vez por barra y en
//--- orden de la mas vieja a la mas nueva.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return;
   double previo = iClose(_Symbol, _Period, desp + 1);

   //--- RSI recursivo. Sin cierre previo (primera barra de la serie) el
   //--- `diff` es NaN: no hay observacion y el estado no se mueve.
   double rsi = TESIS_VACIO;
   if(previo > 0.0 && InpRsiN >= 1)
     {
      double delta = cierre - previo;
      double gan = (delta > 0.0) ?  delta : 0.0;
      double per = (delta < 0.0) ? -delta : 0.0;
      double a = 1.0 / InpRsiN;
      if(g_obs == 0)
        {
         g_media_gan = gan;
         g_media_per = per;
        }
      else
        {
         g_media_gan = (1.0 - a) * g_media_gan + a * gan;
         g_media_per = (1.0 - a) * g_media_per + a * per;
        }
      g_obs++;
      if(g_obs >= InpRsiN)
        {
         if(g_media_gan == 0.0)
            rsi = 0.0;                                  // gana el segundo where
         else if(g_media_per == 0.0)
            rsi = 100.0;
         else
            rsi = 100.0 - 100.0 / (1.0 + g_media_gan / g_media_per);
        }
     }

   double media = 0.0;
   bool hay_media = MediaLarga(desp, media);
   bool uptrend = hay_media && (cierre > media);

   bool cross_up = (!EsVacio(g_rsi_prev)) && (!EsVacio(rsi))
                   && (g_rsi_prev < InpRsiLow) && (rsi >= InpRsiLow);
   bool entrada_raw = cross_up && uptrend;

   bool trend_break = !uptrend;                          // ~uptrend, sin NaN
   bool rsi_exit    = (!EsVacio(rsi)) && (rsi > InpRsiHigh);

   //--- OJO: no hay else. Tras salir, la misma barra puede volver a entrar.
   if(g_en_pos)
     {
      g_barras++;
      if(trend_break || rsi_exit || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
   if(!g_en_pos && entrada_raw)
     {
      g_en_pos = true;
      g_barras = 0;
     }

   //--- `entries` del fuente es la serie CRUDA, no la filtrada por el bucle.
   entrada   = entrada_raw;
   g_rsi_prev = rsi;
  }

//--- Barras cerradas de [InpDesde, barra 1), de la mas vieja a la mas
//--- nueva, solo para formar el estado: aqui no se opera.
void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
      repasadas++;
     }
   Print("TREN_0a2c086e: calentamiento sobre ", repasadas, " barras previas (obs=",
         g_obs, " dentro=", g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_calentado)
     {
      Calentar();
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

   //--- Conflicto: 1 barra segun el .md. El motor ignora las dos. Ver cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
