//+------------------------------------------------------------------+
//| VOLA_gdaxi_1h_54e74358.mq5                                       |
//| Prima de volatilidad realizada: compra la contraccion extrema    |
//| del rango y sale por expansion del ATR o por tiempo.             |
//|                                                                  |
//| EL ATR ES ewm CON adjust=False: LA RECURSION INGENUA             |
//|   Este fuente pide `tr.ewm(alpha=1/15, min_periods=15,           |
//|   adjust=False).mean()`, que SI es y = a*tr + (1-a)*y con        |
//|   y[0] = tr[0]. No es el `EwmMedia` de TesisIndicadores.mqh, que |
//|   implementa adjust=True (el cociente de dos sumas ponderadas) y |
//|   aqui daria otra serie. Tampoco es iATR, que usa Wilder.        |
//|                                                                  |
//|   Como la recursion arrastra TODA la historia, el valor solo     |
//|   coincide con pandas si arranca en la misma barra. Por eso se   |
//|   reconstruye desde la barra mas vieja posterior a InpDesde, y   |
//|   en esa primera barra el True Range es simplemente high - low:  |
//|   pandas no tiene cierre previo y el max(axis=1) lo salta.       |
//|                                                                  |
//| EL PERCENTIL DIVIDE POR 137 Y ES `<=`                            |
//|   `_rank_last` cuenta `(x <= x[-1]).sum() / len(x)` sobre la     |
//|   ventana de 137 ATR, INCLUIDO el de la barra actual, asi que el |
//|   percentil nunca baja de 1/137. La entrada pide `< 0,116418`,   |
//|   es decir 15 valores o menos por debajo. Con `<` en vez de `<=` |
//|   o dividiendo por 136 el umbral caeria en otro escalon.         |
//|                                                                  |
//| EL BUFFER DE ATR SE RECONSTRUYE, NO SE ACUMULA "AL PASAR"        |
//|   El tester adelanta el arranque y no dispara OnTick sobre la    |
//|   historia que deja atras: sin rehacerlo, ni la recursion ni la  |
//|   ventana de 137 serian las de pandas. Si el buffer no termina   |
//|   en la barra anterior a la que se procesa, se rehace entero.    |
//|                                                                  |
//| Entradas y salidas las emite la propia maquina de estados, solo  |
//| cuando corresponde: 446 y 446, sin una sola barra en conflicto.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNAtr        = 15;                  // n_atr
input int      InpNVentana    = 137;                 // n_ventana
input double   InpPctEntrada  = 0.11641890376732072; // pct_entrada
input double   InpMultSalida  = 2.085789097669632;   // mult_salida
input int      InpHoldMax     = 50;                  // hold_max
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

//--- Recursion del ewm y ventana movil de ATR.
double   g_y      = 0.0;
int      g_vistos = 0;
double   g_ring[];
int      g_ns     = 0;

//--- Maquina de estados del fuente.
bool     g_pos    = false;
double   g_ate    = 0.0;   // atr_entrada
int      g_barras = 0;
datetime g_ultima = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- True Range de la barra `desp`. En la primera barra de la serie no hay
//--- cierre previo y vale high - low, igual que en pandas.
bool TrueRangeEn(const int desp, const bool primera, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol,  _Period, desp);
   if(h <= 0.0 || l <= 0.0)
      return(false);
   if(primera)
     {
      salida = h - l;
      return(true);
     }
   double p = iClose(_Symbol, _Period, desp + 1);
   if(p <= 0.0)
      return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
   return(true);
  }

void EmpujarAtr(const double v)
  {
   if(g_ns < InpNVentana)
     {
      ArrayResize(g_ring, g_ns + 1);
      g_ring[g_ns] = v;
      g_ns++;
      return;
     }
   for(int k = 1; k < g_ns; k++) g_ring[k - 1] = g_ring[k];
   g_ring[g_ns - 1] = v;
  }

//--- (x <= x[-1]).sum() / len(x), con len(x) = InpNVentana.
double PercentilUltimo(void)
  {
   double ultimo = g_ring[g_ns - 1];
   int cuenta = 0;
   for(int k = 0; k < g_ns; k++)
      if(g_ring[k] <= ultimo) cuenta++;
   return((double)cuenta / InpNVentana);
  }

//--- Un paso del bucle del fuente sobre la barra `desp`.
void Paso(const int desp, const bool primera, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double tr = 0.0;
   if(!TrueRangeEn(desp, primera, tr))
      return;

   //--- adjust=False: y[0] = tr[0]; y[i] = a*tr[i] + (1-a)*y[i-1].
   double alpha = 1.0 / InpNAtr;
   g_y = (g_vistos == 0) ? tr : (alpha * tr + (1.0 - alpha) * g_y);
   g_vistos++;
   bool hay_atr = (g_vistos >= InpNAtr);      // min_periods
   if(hay_atr)
      EmpujarAtr(g_y);

   bool hay_pct = (g_ns >= InpNVentana);
   bool contraccion = hay_pct && (PercentilUltimo() < InpPctEntrada);
   bool alcista = iClose(_Symbol, _Period, desp) > iOpen(_Symbol, _Period, desp);
   bool bruta = contraccion && alcista;

   if(!g_pos)
     {
      if(bruta && hay_atr && g_y > 0.0)
        {
         entrada  = true;
         g_pos    = true;
         g_ate    = g_y;
         g_barras = 0;
        }
      return;
     }

   g_barras++;
   bool expansion = hay_atr && (g_y >= InpMultSalida * g_ate);
   if(expansion || g_barras >= InpHoldMax)
     {
      salida   = true;
      g_pos    = false;
      g_ate    = 0.0;
      g_barras = 0;
     }
  }

//--- Rehace la recursion, la ventana de 137 y la maquina desde la barra mas
//--- vieja posterior a InpDesde hasta la 2. Ver la cabecera.
void Reconstruir(void)
  {
   g_y = 0.0; g_vistos = 0;
   ArrayResize(g_ring, 0); g_ns = 0;
   g_pos = false; g_ate = 0.0; g_barras = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;

   for(int d = viejo; d >= 2; d--)
     {
      bool e = false, s = false;
      Paso(d, d == viejo, e, s);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- El buffer tiene que terminar en la barra inmediatamente anterior.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada = false, salida = false;
   Paso(1, false, entrada, salida);

   //--- Conflicto: 0 barras. La maquina no puede emitir las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
