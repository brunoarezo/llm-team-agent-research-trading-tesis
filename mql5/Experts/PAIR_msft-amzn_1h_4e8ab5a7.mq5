//+------------------------------------------------------------------+
//| PAIR_msft-amzn_1h_4e8ab5a7.mq5                                   |
//| Reversion del spread msft-amzn por z-score del log-spread         |
//| (log a - log b), con filtro de DIRECCION COMUN: las dos patas     |
//| tienen que haberse movido en el mismo sentido en ventana_signo.   |
//|                                                                  |
//| EL FILTRO SOLO BLOQUEA LA ENTRADA                                 |
//|   mismo_signo = sign(ret_a) == sign(ret_b), ret != 0 en las dos,  |
//|   con ret = log(c) - log(c.shift(ventana_signo)) sobre el indice  |
//|   intersecado. La salida (abs(z) < umbral_salida) no lo lee.      |
//|                                                                  |
//| LA MAQUINA DE ESTADOS RECORRE TODAS LAS BARRAS                    |
//|   Sin `continue`: con z NaN no hay entrada ni salida por z, pero  |
//|   el contador avanza y hold_max puede cerrar.                     |
//|                                                                  |
//| SALE Y VUELVE A ENTRAR EN LA MISMA BARRA: 86 VECES (medido)       |
//|   El bucle evalua la salida y despues, sin `else`, la entrada:    |
//|   con hold_max 8 el spread sigue lejos y la maquina sale y entra  |
//|   del mismo lado en la misma barra (50 largas, 36 cortas). El     |
//|   motor anula esa entrada contra esa salida y la posicion SIGUE   |
//|   ABIERTA hasta la proxima salida de la maquina, ocho barras      |
//|   despues: 49 operaciones de Python duran 16 o 24 barras por eso. |
//|   Ejecutar() lo replica; un port que cerrara ahi saldria antes.   |
//|                                                                  |
//| EL ESTADO SE CALIENTA (Calentar) aunque aqui no haga falta: la    |
//| primera entrada de Python es la barra 168 y el arranque del       |
//| tester ronda la 105. Se deja por regla.                           |
//|                                                                  |
//| ddof=1, umbrales estrictos.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentanaZ     = 169;                   // ventana_z
input double   InpUmbralZ      = 1.989247979889866;     // umbral_z
input double   InpUmbralSalida = 0.1907569430940005;    // umbral_salida
input int      InpVentanaSigno = 22;                    // ventana_signo
input int      InpHoldMax      = 8;                     // hold_max
input string   InpSimboloB     = "AMZN_TESIS_1H";       // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int      posicion = 0;    // 0 plano, 1 largo el spread, -1 corto
int      dentro   = 0;    // barras en posicion, como bars_in_pos
datetime g_ultima = 0;    // ultima barra que ya paso por Paso()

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

//--- log(a) - log(b) de la barra `desp`. La pata B se lee por marca de tiempo.
bool Spread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca) - MathLog(cb);
   return(true);
  }

//--- Signo como entero: -1, 0 o 1.
int Signo(const double x) { return((x > 0.0) ? 1 : ((x < 0.0) ? -1 : 0)); }

//--- sign(ret_a) == sign(ret_b) con los dos retornos distintos de cero.
//--- ret = log(c) - log(c.shift(k)): la barra k posiciones atras de A, y la de
//--- B con su misma hora. Si falta alguna, el retorno es NaN y no hay signo.
bool MismoSigno(const int desp, const int k)
  {
   double ca0 = iClose(_Symbol, _Period, desp);
   double cak = iClose(_Symbol, _Period, desp + k);
   if(ca0 <= 0.0 || cak <= 0.0) return(false);
   double cb0 = 0.0, cbk = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb0)) return(false);
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp + k), cbk)) return(false);
   double ra = MathLog(ca0) - MathLog(cak);
   double rb = MathLog(cb0) - MathLog(cbk);
   return(Signo(ra) == Signo(rb) && ra != 0.0 && rb != 0.0);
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
   bool hay_z = MediaYDesv(desp, InpVentanaZ, media, desv) && desv > 0.0
                && Spread(desp, s);
   double z = hay_z ? (s - media) / desv : 0.0;

   bool valido   = hay_z && MismoSigno(desp, InpVentanaSigno);
   bool ent_l    = valido && z < -InpUmbralZ;
   bool ent_c    = valido && z > InpUmbralZ;
   bool sal_z    = hay_z && MathAbs(z) < InpUmbralSalida;

   //--- Primero la salida y despues, SIN else, la entrada (ver cabecera).
   if(posicion == 1)
     {
      dentro++;
      if(sal_z || dentro >= InpHoldMax)
        { xl = true; posicion = 0; dentro = 0; }
     }
   else if(posicion == -1)
     {
      dentro++;
      if(sal_z || dentro >= InpHoldMax)
        { xs = true; posicion = 0; dentro = 0; }
     }

   if(posicion == 0)
     {
      if(ent_l)       { el = true; posicion = 1;  dentro = 0; }
      else if(ent_c)  { es = true; posicion = -1; dentro = 0; }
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
//--- VectorBT sobre las 8 estrategias de esta tanda, 0 diferencias; aqui
//--- decide 86 barras):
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
