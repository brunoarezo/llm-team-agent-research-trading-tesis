//+------------------------------------------------------------------+
//| INTR_gdaxi_1h_2e405a97.mq5                                       |
//| Apertura europea del gdaxi tras un cierre debil de Wall Street:  |
//| si la primera barra del dia abre con hueco a la baja y cae mas   |
//| de k_atr, compra y busca el cierre del hueco, con stop por ATR,  |
//| tope de hold_bars barras y salida forzada al acabar la sesion.   |
//|                                                                  |
//| LA SENAL SE MARCA EN LA BARRA SIGUIENTE A LA QUE DECIDE          |
//|   El fuente calcula `valid` en la barra i y escribe              |
//|   `entries[i+1] = True`. Como el motor ejecuta en la apertura de |
//|   la barra siguiente a la senal, la compra cae en la apertura de |
//|   i+2. Aqui eso es un estado PENDIENTE: la barra i deja la senal |
//|   armada y la barra i+1 la emite. El precio de referencia del    |
//|   stop es `open[i+1]`, no el precio realmente ejecutado.         |
//|                                                                  |
//| LA SALIDA POR CAMBIO DE SESION SE MARCA EN LA BARRA ANTERIOR     |
//|   `if session[j] != entry_session: exit_idx = j - 1`. Una senal  |
//|   en j-1 se ejecuta en la apertura de j, asi que la comprobacion |
//|   mira la fecha de la barra QUE SE ESTA ABRIENDO: iTime(...,0).  |
//|   Solo su marca de tiempo, nunca su precio. Por eso el orden de  |
//|   cada barra es: primero las salidas por objetivo, stop y plazo  |
//|   (j = barra cerrada), y solo si ninguna dispara, el cambio de   |
//|   sesion de la barra siguiente (j+1).                            |
//|                                                                  |
//| EL ATR EXCLUYE LA BARRA QUE DECIDE Y ES MEDIA SIMPLE             |
//|   `tr.shift(1).rolling(atr_n, min_periods=atr_n).mean()`: las    |
//|   atr_n barras ANTERIORES. Media simple del TR, nunca iATR.      |
//|   `prev_session_close` es el cierre de la barra previa, que en   |
//|   la primera barra del dia es el ultimo de la sesion pasada.     |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick. Calentar() repasa [InpDesde, barra 1) sin operar. Sin  |
//|   conflictos en el `.md` (0); la guarda va igual.                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpKAtr     = 0.4908846178414002;   // k_atr
input double   InpGapMin   = 0.3251400774527979;   // gap_min
input int      InpAtrN     = 8;                    // atr_n
input int      InpHoldBars = 3;                    // hold_bars
input double   InpStopAtr  = 1.2844371224866473;   // stop_atr
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define EST_FUERA     0
#define EST_PENDIENTE 1
#define EST_DENTRO    2

CTesisArnes arnes;

int    g_estado  = EST_FUERA;
double g_target  = 0.0;        // target_close = prev_session_close[i]
double g_atr     = 0.0;        // atr[i] de la barra que valido
double g_stop    = 0.0;
long   g_sesion  = 0;          // session[entry_idx]
int    g_bars    = 0;          // bars_held
bool   g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple del TR de las `n` barras que terminan en `desp`.
bool AtrMedia(const int desp, const int n, double &salida)
  {
   salida = 0.0;
   if(n < 1)
      return(false);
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

//--- `valid` del fuente en la barra cerrada `desp`; devuelve tambien el ATR y
//--- el cierre de la sesion previa para armar la operacion.
bool Valida(const int desp, double &atr, double &target)
  {
   atr = 0.0; target = 0.0;

   datetime t  = iTime(_Symbol, _Period, desp);
   datetime tp = iTime(_Symbol, _Period, desp + 1);
   if(t == 0 || tp == 0)
      return(false);
   //--- is_first_bar: cambia la fecha respecto de la barra anterior.
   if((long)t / 86400 == (long)tp / 86400)
      return(false);

   double cierre   = iClose(_Symbol, _Period, desp);
   double apertura = iOpen(_Symbol,  _Period, desp);
   double previo   = iClose(_Symbol, _Period, desp + 1);
   if(cierre <= 0.0 || apertura <= 0.0 || previo <= 0.0)
      return(false);
   if(!(cierre < apertura))
      return(false);

   //--- El ATR excluye la barra que decide: arranca en desp+1.
   if(!AtrMedia(desp + 1, InpAtrN, atr))
      return(false);
   if(!(atr > 0.0))
      return(false);

   double bar_drop = (apertura - cierre) / atr;
   if(!(bar_drop >= InpKAtr))
      return(false);

   double gap = (previo - cierre) / atr;
   if(!(gap >= InpGapMin))
      return(false);

   target = previo;
   return(true);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0)
      return;
   long dia = (long)t / 86400;

   //--- Fecha de la barra SIGUIENTE (la que se esta abriendo cuando desp = 1):
   //--- solo la marca de tiempo, que es lo unico que existe en ese instante.
   datetime t_sig = iTime(_Symbol, _Period, desp - 1);
   bool hay_sig = (t_sig > 0);
   long dia_sig = hay_sig ? (long)t_sig / 86400 : 0;

   if(g_estado == EST_PENDIENTE)
     {
      //--- entries[entry_idx] = True. j = entry_idx no comprueba cierres.
      entrada = true;
      double apertura = iOpen(_Symbol, _Period, desp);
      g_sesion = dia;
      g_stop   = apertura - InpStopAtr * g_atr;
      g_bars   = 0;
      g_estado = EST_DENTRO;
      //--- j = entry_idx + 1 con otra sesion -> exit_idx = entry_idx.
      if(hay_sig && dia_sig != g_sesion)
        {
         salida   = true;
         g_estado = EST_FUERA;
        }
      return;
     }

   if(g_estado == EST_DENTRO)
     {
      //--- Estar aqui ya implica session[j] == entry_session: el cambio de
      //--- sesion de esta barra se comprobo al evaluar la anterior.
      double cierre = iClose(_Symbol, _Period, desp);
      g_bars++;
      bool sale = false;
      if(cierre > 0.0)
        {
         if(cierre >= g_target)            sale = true;   // objetivo
         else if(cierre <= g_stop)         sale = true;   // stop
        }
      if(!sale && g_bars >= InpHoldBars)   sale = true;   // plazo
      if(!sale && hay_sig && dia_sig != g_sesion)
         sale = true;                                     // fin de sesion
      if(sale)
        {
         salida   = true;
         g_estado = EST_FUERA;
        }
      return;
     }

   //--- EST_FUERA: se comprueba `valid` y la entrada queda armada para la
   //--- barra siguiente.
   double atr = 0.0, target = 0.0;
   if(Valida(desp, atr, target))
     {
      g_atr    = atr;
      g_target = target;
      g_estado = EST_PENDIENTE;
     }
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
   Print("INTR_2e405a97: calentamiento sobre ", repasadas, " barras previas (estado=",
         g_estado, ")");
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

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
