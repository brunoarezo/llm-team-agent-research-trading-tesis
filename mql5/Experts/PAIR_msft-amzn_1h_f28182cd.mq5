//+------------------------------------------------------------------+
//| PAIR_msft-amzn_1h_f28182cd.mq5                                   |
//| Reversion del spread msft-amzn por z-score del log-cociente       |
//| log(a / b), con CONFIRMACION de dos barras en la entrada.         |
//|                                                                  |
//| EL z ANTERIOR ES EL DE LA BARRA ANTERIOR DEL INDICE               |
//|   zscore.shift(1) sobre el indice intersecado: el z de la ultima  |
//|   barra que existio. Se guarda en g_z_ant al terminar cada Paso() |
//|   (solo las barras que existen pasan por ahi), asi que es el      |
//|   shift del fuente y no el desplazamiento +1 de A.                |
//|                                                                  |
//| UNA BARRA SIN z O SIN z ANTERIOR NO CUENTA NADA                   |
//|   `if not valid_vals[i]: continue`, sin tocar el contador.        |
//|                                                                  |
//| LA SALIDA NO ES SIMETRICA EN abs(z)                               |
//|   Largo sale con z >= -z_out, corto con z <= z_out (o hold_max).  |
//|                                                                  |
//| EL ESTADO SE CALIENTA (Calentar) aunque aqui no haga falta: la    |
//| primera entrada de Python es la barra 130 y el arranque del       |
//| tester ronda la 105; el z anterior tambien sale de ahi.           |
//|                                                                  |
//| EL MOTOR SE APLICA APARTE DE LA MAQUINA DE ESTADOS (Ejecutar).    |
//| Entrada y salida en la misma barra: 0 (medido).                   |
//|                                                                  |
//| ddof=1, umbrales estrictos de entrada, no estrictos de salida.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpZWin      = 108;                   // z_win
input double   InpZIn       = 1.9343999852017522;    // z_in
input double   InpZOut      = 0.38287383087566224;   // z_out
input int      InpHoldMax   = 127;                   // hold_max
input string   InpSimboloB  = "AMZN_TESIS_1H";       // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int      posicion = 0;    // 0 plano, 1 largo el spread, -1 corto
int      dentro   = 0;    // barras en posicion, como bars_in_pos
datetime g_ultima = 0;    // ultima barra que ya paso por Paso()
double   g_z_ant     = 0.0;    // z de la barra anterior del indice
bool     g_hay_z_ant = false;  // ...y si existia (NaN = false)

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- La barra `desp` existe en el indice intersecado: A y B con la misma hora.
bool Existe(const int desp)
  {
   if(iClose(_Symbol, _Period, desp) <= 0.0) return(false);
   double cb = 0.0;
   return(arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb));
  }

//--- log(a / b) de la barra `desp`. La pata B se lee por marca de tiempo.
bool Spread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca / cb);
   return(true);
  }

//--- Media y desviacion (ddof=1) de la ventana de `n` barras que TERMINA en `desp`.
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

//--- Un paso del bucle del fuente sobre la barra `desp`: avanza la maquina
//--- de estados y deja las cuatro senales. Falso si la barra no existe.
bool Paso(const int desp, bool &el, bool &xl, bool &es, bool &xs)
  {
   el = false; xl = false; es = false; xs = false;
   if(!Existe(desp))
      return(false);

   double media = 0.0, desv = 0.0, s = 0.0;
   bool hay_z = MediaYDesv(desp, InpZWin, media, desv) && desv > 0.0
                && Spread(desp, s);
   double z = hay_z ? (s - media) / desv : 0.0;

   //--- shift(1): el de la barra anterior, y se deja este para la siguiente.
   double z_prev   = g_z_ant;
   bool   hay_prev = g_hay_z_ant;
   g_z_ant     = z;
   g_hay_z_ant = hay_z;

   if(!hay_z || !hay_prev)
      return(true);                     // not valid: continue, sin contar

   if(posicion == 0)
     {
      if(z < -InpZIn && z_prev < -InpZIn)      { el = true; posicion = 1;  dentro = 0; }
      else if(z > InpZIn && z_prev > InpZIn)   { es = true; posicion = -1; dentro = 0; }
     }
   else if(posicion == 1)
     {
      dentro++;
      if(z >= -InpZOut || dentro >= InpHoldMax)
        { xl = true; posicion = 0; dentro = 0; }
     }
   else
     {
      dentro++;
      if(z <= InpZOut || dentro >= InpHoldMax)
        { xs = true; posicion = 0; dentro = 0; }
     }
   return(true);
  }

//--- Repasa sin operar las barras posteriores a g_ultima (al empezar, desde
//--- InpDesde) hasta la 2. En el tester solo trabaja la primera vez: cubre la
//--- historia que el arranque desplazado no pasa por OnTick.
void Calentar(void)
  {
   int viejo;
   if(g_ultima == 0)
     {
      viejo = Bars(_Symbol, _Period) - 1;
      while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
         viejo--;
     }
   else
      viejo = iBarShift(_Symbol, _Period, g_ultima, false) - 1;

   for(int d = viejo; d >= 2; d--)
     {
      datetime t = iTime(_Symbol, _Period, d);
      if(t == 0 || t < InpDesde || t <= g_ultima)
         continue;
      bool el, xl, es, xs;
      Paso(d, el, xl, es, xs);
      g_ultima = t;
     }
  }

//--- Lo que hace from_signals con las cuatro senales del par (medido contra
//--- VectorBT sobre las 8 estrategias de esta tanda, 0 diferencias):
//---   * la salida es la union xl|xs y vale para las dos patas;
//---   * entrada y salida del MISMO lado en la misma barra se anulan: con la
//---     posicion abierta de ese lado no se cierra, y plano no se abre;
//---   * una entrada del lado contrario sin salida cierra (Close) y no gira;
//---   * cerrar y abrir en la misma barra no ocurre nunca.
void Ejecutar(const bool el, const bool xl, const bool es, const bool xs)
  {
   bool x = (xl || xs);
   if(arnes.Abierto())
     {
      bool cierra = arnes.SpreadLargo() ? ((x && !el) || (es && !x && !el))
                                        : ((x && !es) || (el && !x && !es));
      if(cierra)
         arnes.Cerrar();
      return;
     }
   if(x || (el && es))
      return;
   if(el)
      arnes.AbrirSpread(true);
   else if(es)
      arnes.AbrirSpread(false);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   Calentar();

   datetime t1 = iTime(_Symbol, _Period, 1);
   if(t1 <= g_ultima)
      return;
   bool el, xl, es, xs;
   bool existe = Paso(1, el, xl, es, xs);
   g_ultima = t1;
   if(existe)
      Ejecutar(el, xl, es, xs);
  }
//+------------------------------------------------------------------+
