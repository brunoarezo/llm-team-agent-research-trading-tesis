//+------------------------------------------------------------------+
//| PAIR_msft-amzn_4h_d0dd3241.mq5                                   |
//| Reversion del spread msft-amzn por z-score del log-spread         |
//| (log a - log b), sin filtros.                                     |
//|                                                                  |
//| UNA BARRA SIN z NO CUENTA NADA                                    |
//|   `if np.isnan(zi): continue` salta la barra entera antes de      |
//|   tocar la posicion o el contador.                                 |
//|                                                                  |
//| LA SALIDA ES SIMETRICA: abs(z) < exit_z o hold_max, para los dos  |
//| lados.                                                            |
//|                                                                  |
//| EL ESTADO SE CALIENTA                                             |
//|   Con lookback 51 en 4h de acciones (dos barras por dia), el z ya |
//|   es valido unas 50 barras antes del arranque desplazado del      |
//|   tester: medido en Python, 2 aperturas caen antes y UNA cruza el |
//|   arranque. Calentar() repasa la maquina de estados desde         |
//|   InpDesde sin operar, asi la primera barra operable ve la misma  |
//|   posicion que el fuente.                                          |
//|                                                                  |
//| EL MOTOR SE APLICA APARTE DE LA MAQUINA DE ESTADOS                |
//|   El fuente decide las cuatro senales; Ejecutar() replica lo que  |
//|   hace from_signals con ellas (ver la funcion). Aqui entrada y    |
//|   salida en la misma barra: 0 (medido).                            |
//|                                                                  |
//| ddof=1, umbrales estrictos.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpLookback  = 51;                    // lookback
input double   InpEntryZ    = 1.7098839181436798;    // entry_z
input double   InpExitZ     = 0.9997017547802289;    // exit_z
input int      InpHoldMax   = 80;                    // hold_max
input string   InpSimboloB  = "AMZN_TESIS_4H";       // segunda pata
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
   bool hay_z = MediaYDesv(desp, InpLookback, media, desv) && desv > 0.0
                && Spread(desp, s);
   if(!hay_z)
      return(true);                     // z NaN: continue, sin contar

   double z = (s - media) / desv;

   if(posicion == 0)
     {
      if(z < -InpEntryZ)      { el = true; posicion = 1;  dentro = 0; }
      else if(z > InpEntryZ)  { es = true; posicion = -1; dentro = 0; }
     }
   else if(posicion == 1)
     {
      dentro++;
      if(MathAbs(z) < InpExitZ || dentro >= InpHoldMax)
        { xl = true; posicion = 0; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpExitZ || dentro >= InpHoldMax)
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
