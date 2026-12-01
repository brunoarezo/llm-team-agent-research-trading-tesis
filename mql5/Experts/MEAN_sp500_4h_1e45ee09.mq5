//+------------------------------------------------------------------+
//| MEAN_sp500_4h_1e45ee09.mq5                                       |
//| Port de "Pullback RSI(2) en tendencia alcista del S&P 500"       |
//| (Connors).                                                        |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL RSI NO ES EL DE WILDER, ASI QUE NO SE PUEDE USAR iRSI          |
//|   El fuente suaviza con `ewm(alpha=1/2, adjust=True)`, que es una |
//|   media ponderada de TODO el pasado renormalizada por la suma de  |
//|   los pesos. `iRSI` y la recursion ingenua usan Wilder, que da    |
//|   otra serie. Con alpha=0.5 los pesos caen a la mitad por barra,  |
//|   asi que 60 barras bastan para reproducirla al limite del double.|
//|                                                                  |
//| LA PRIMERA DIFERENCIA ES NaN                                      |
//|   `close.diff()` deja NaN en la barra 0 y `min_periods=2` exige   |
//|   dos observaciones validas: la serie empieza en la tercera barra.|
//|                                                                  |
//| LA SALIDA MIRA HACIA ADELANTE EN EL FUENTE, PERO ES CAUSAL        |
//|   `exit_trigger.iloc[idx+1 : idx+max_hold+1]` se lee como futuro, |
//|   pero equivale a: desde la barra siguiente a la entrada, salir   |
//|   en la primera con RSI alto y, si no la hay, a las `max_hold`.   |
//|   Eso es una maquina de estados corriente.                        |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpTrendLen = 218;   // media de la tendencia
input int      InpOversold = 14;    // RSI que marca la sobreventa
input int      InpExitRsi  = 89;    // RSI que cierra
input int      InpMaxHold  = 14;    // tope de barras en posicion
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

// Con alpha = 0.5 el peso de la barra n-esima hacia atras es 2^-n:
// mas alla de 60 no queda nada que un double pueda representar.
#define COLA_EWM 60

CTesisArnes arnes;

// `siguiendo` NO es "hay posicion abierta". El fuente construye la mascara de
// salidas con su propio recorrido sobre las entradas CRUDAS (el guardia
// `idx <= last_exit`), y el motor decide aparte si opera o no. Los dos estados
// coinciden casi siempre y se separan justo en la barra que lleva entrada y
// salida a la vez, que el motor descarta entera y este no.
bool siguiendo     = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| RSI(2) con el suavizado `ewm(adjust=True)` de pandas.             |
//+------------------------------------------------------------------+
bool Rsi2(const int desplaz, double &salida)
  {
   int n = COLA_EWM + 1;               // un cierre extra para la diferencia
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n)
      return(false);

   // c[] va de vieja a reciente. Las diferencias van de c[1] a c[n-1].
   double alpha = 0.5;
   double num_g = 0.0, num_p = 0.0, den = 0.0;
   double peso = 1.0;                  // peso de la barra mas reciente
   for(int i = n - 1; i >= 1; i--)
     {
      double d = c[i] - c[i - 1];
      num_g += peso * (d > 0.0 ?  d : 0.0);
      num_p += peso * (d < 0.0 ? -d : 0.0);
      den   += peso;
      peso  *= (1.0 - alpha);
     }
   if(den == 0.0)
      return(false);

   double media_g = num_g / den;
   double media_p = num_p / den;
   if(media_p == 0.0)
     {
      // rs = inf -> rsi = 100. Si ademas no hubo ganancias, pandas da NaN.
      if(media_g == 0.0)
         return(false);
      salida = 100.0;
      return(true);
     }
   double rs = media_g / media_p;
   salida = 100.0 - (100.0 / (1.0 + rs));
   return(true);
  }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo)
      return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double rsi, sma;
   bool hay_rsi = Rsi2(1, rsi);
   bool hay_sma = MediaCierres(1, InpTrendLen, sma);

   // La entrada es una mascara cruda: se evalua siempre, haya posicion o no.
   bool entrada = hay_rsi && hay_sma && cierre > sma && rsi < InpOversold;

   bool salida = false;
   if(siguiendo)
     {
      barras_dentro++;
      // Primera barra con RSI alto, o el tope. Nunca antes de la siguiente
      // a la entrada: el fuente empieza a mirar en `idx + 1`.
      if((hay_rsi && rsi > InpExitRsi) || barras_dentro >= InpMaxHold)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }

   // El guardia `idx <= last_exit`: una entrada en la MISMA barra en que se
   // cerro el seguimiento anterior no abre uno nuevo.
   if(!siguiendo && !salida && entrada)
     {
      siguiendo = true;
      barras_dentro = 0;
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
