//+------------------------------------------------------------------+
//| PAIR_msft-aapl_1h_09a6576a.mq5                                   |
//| Reversion del spread msft-aapl por desviacion del COCIENTE        |
//| normalizado (a / b, sin logaritmo), con stop por z extremo.       |
//|                                                                  |
//| EL COCIENTE NO LLEVA LOG                                          |
//|   ratio = close_a / close_b; media y desviacion (ddof=1) de esa   |
//|   serie, z = (ratio - media) / desv con inf -> NaN.               |
//|                                                                  |
//| UNA BARRA SIN z CUENTA PLAZO PERO NO EVALUA                       |
//|   `if np.isnan(zi): if posicion != 0: barras_en_pos += 1;         |
//|   continue`: ni entra ni sale esa barra, ni siquiera por          |
//|   hold_max (se evalua en la siguiente valida).                    |
//|                                                                  |
//| LA SALIDA TIENE TRES GATILLOS, IGUALES PARA LOS DOS LADOS         |
//|   abs(z) < umbral_salida, abs(z) > umbral_stop o hold_max.        |
//|                                                                  |
//| EL ESTADO SE CALIENTA                                             |
//|   Con ventana 98 en 1h el z es valido desde la barra 97, antes    |
//|   del arranque desplazado del tester (~105): medido en Python, la |
//|   primera apertura (barra 97) cae antes y CRUZA el arranque.      |
//|   Calentar() repasa la maquina de estados desde InpDesde sin      |
//|   operar.                                                          |
//|                                                                  |
//| EL MOTOR SE APLICA APARTE DE LA MAQUINA DE ESTADOS (Ejecutar).    |
//| Entrada y salida en la misma barra: 0 (medido).                   |
//|                                                                  |
//| ddof=1, umbrales estrictos.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana        = 98;                    // ventana
input double   InpUmbralEntrada  = 2.11776223455561;      // umbral_entrada
input double   InpUmbralSalida   = 1.1308146802830978;    // umbral_salida
input double   InpUmbralStop     = 5.761840675522754;     // umbral_stop
input int      InpHoldMax        = 51;                    // hold_max
input string   InpSimboloB       = "AAPL_TESIS_1H";       // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int      posicion = 0;    // 0 plano, 1 largo el spread, -1 corto
int      dentro   = 0;    // barras en posicion, como barras_en_pos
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

//--- Cociente a / b de la barra `desp`, SIN log. B se lee por marca de tiempo.
bool Spread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = ca / cb;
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
   bool hay_z = MediaYDesv(desp, InpVentana, media, desv) && desv > 0.0
                && Spread(desp, s);
   if(!hay_z)
     {
      if(posicion != 0)
         dentro++;                      // z NaN: cuenta plazo y continue
      return(true);
     }

   double z = (s - media) / desv;

   if(posicion == 0)
     {
      if(z < -InpUmbralEntrada)      { el = true; posicion = 1;  dentro = 0; }
      else if(z > InpUmbralEntrada)  { es = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpUmbralSalida || MathAbs(z) > InpUmbralStop
         || dentro >= InpHoldMax)
        {
         if(posicion == 1) xl = true; else xs = true;
         posicion = 0; dentro = 0;
        }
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
