//+------------------------------------------------------------------+
//| PAIR_gbpusd-eurusd_4h_041c2087.mq5                               |
//| Reversion del spread libra-dolar frente a euro-dolar por z-score |
//| del log-spread, con exigencia de amplitud minima del residuo.    |
//|                                                                  |
//| EL z ES EL DE LA PROPIA BARRA, SIN shift                         |
//|   Al reves que `9f1df581` y `4447bcfd`, del mismo par: aqui la   |
//|   senal de la barra i usa el z de la barra i. En MQL5 eso es la  |
//|   ultima barra cerrada, el indice 1, y la ventana de 92 barras   |
//|   empieza ahi. Tampoco hay diferencia de dislocacion.            |
//|                                                                  |
//| EL FILTRO DE AMPLITUD NO ENTRA EN LA SALIDA                      |
//|   `amplitud_ok` (desv*100 > 0,39675) condiciona `barato` y       |
//|   `caro`, pero `cerca_centro` solo pide `valido & |z| < z_salida`|
//|   con `<` estricto. Una posicion abierta puede cerrarse en una   |
//|   barra de amplitud insuficiente.                                |
//|                                                                  |
//| UNA BARRA NO VALIDA *SI* CUENTA PLAZO                            |
//|   El bucle del fuente no salta las barras sin z: entra en la     |
//|   rama de posicion, incrementa el contador y solo no encuentra   |
//|   `cerca_centro`. Asi que con 96 barras sin z validas se sale    |
//|   igual por plazo. Su hermano `7ba9304c` hace lo contrario.      |
//|                                                                  |
//| SIN CONFLICTOS, POR LA FORMA DEL BUCLE                           |
//|   Las cuatro senales salen de un if/elif/else, asi que una barra |
//|   no puede llevar salida y entrada. Medido con run_pair_backtest |
//|   sobre las 12.812 barras intersecadas: el&sl, ec&sc, el&sc y    |
//|   ec&sl valen 0, y el motor abre 124 veces para 124 entradas     |
//|   (56 largas + 68 cortas). No hace falta guarda de conflicto.    |
//|                                                                  |
//| EL ESTADO SE RECONSTRUYE DESDE LA HISTORIA                       |
//|   La primera entrada real cae en la barra 91, la primera que     |
//|   tiene ventana completa, y el tester adelanta el arranque unas  |
//|   100 barras sin disparar OnTick sobre ellas: acumulando estado  |
//|   "al pasar" esa apertura se perderia. Si el estado no viene de  |
//|   la barra anterior, el bucle se replica desde InpDesde.         |
//|                                                                  |
//| ddof=1: `std()` sin argumento. Desviacion cero = z invalido.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana      = 92;                  // ventana
input double   InpZEntrada     = 1.8070981323401993;  // z_entrada
input double   InpZSalida      = 0.6210137742812323;  // z_salida
input double   InpAmplitudMin  = 0.3967520296251079;  // amplitud_min
input int      InpHoldMax      = 96;                  // hold_max
input string   InpSimboloB     = "EURUSD_TESIS_4H";   // segunda pata
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: en_largo / en_corto / barras_en_pos.
int      g_pos    = 0;
int      g_barras = 0;
datetime g_ultima = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Log-spread de la barra `desp`. La pata B se lee por marca de tiempo.
bool Spread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca) - MathLog(cb);
   return(true);
  }

//--- Media y desviacion muestral (ddof=1) de la ventana que TERMINA en `desp`.
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   double s[];
   ArrayResize(s, n);
   for(int k = 0; k < n; k++)
      if(!Spread(desp + n - 1 - k, s[k]))
         return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += s[k];
   media = suma / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (s[k] - media) * (s[k] - media);
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

//--- Un paso del bucle del fuente sobre la barra `desp`.
void Paso(const int desp, bool &entrada_larga, bool &entrada_corta, bool &salida)
  {
   entrada_larga = false;
   entrada_corta = false;
   salida        = false;

   double media = 0.0, desv = 0.0, s = 0.0;
   bool valido = MediaYDesv(desp, InpVentana, media, desv) && desv > 0.0
                 && Spread(desp, s);

   double z = 0.0;
   bool amplitud_ok = false, cerca_centro = false;
   if(valido)
     {
      z = (s - media) / desv;
      amplitud_ok  = (desv * 100.0 > InpAmplitudMin);
      cerca_centro = (MathAbs(z) < InpZSalida);
     }

   //--- Una barra no valida entra igual en la rama de posicion. Ver cabecera.
   if(g_pos != 0)
     {
      g_barras++;
      if(cerca_centro || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_pos    = 0;
         g_barras = 0;
        }
      return;
     }

   if(!valido || !amplitud_ok)
      return;

   if(z < -InpZEntrada)
     {
      entrada_larga = true;
      g_pos         = 1;
      g_barras      = 0;
     }
   else
      if(z > InpZEntrada)
        {
         entrada_corta = true;
         g_pos         = -1;
         g_barras      = 0;
        }
  }

//--- Replica el bucle desde la barra mas vieja posterior a InpDesde hasta la
//--- 2. Ver la cabecera: el tester no dispara OnTick sobre esa historia.
void Reconstruir(void)
  {
   g_pos    = 0;
   g_barras = 0;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      bool el = false, ec = false, sa = false;
      Paso(d, el, ec, sa);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- El estado tiene que venir de la barra inmediatamente anterior.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada_larga = false, entrada_corta = false, salida = false;
   Paso(1, entrada_larga, entrada_corta, salida);

   //--- El if/elif/else del fuente excluye salida y entrada en la misma
   //--- barra: 0 conflictos medidos. No hay guarda que poner.
   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
