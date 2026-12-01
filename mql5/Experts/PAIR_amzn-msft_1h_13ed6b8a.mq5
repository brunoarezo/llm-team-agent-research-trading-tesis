//+------------------------------------------------------------------+
//| PAIR_amzn-msft_1h_13ed6b8a.mq5                                   |
//| Reversion del spread amzn-msft por z-score del log-cociente       |
//| log(a / b), con filtro de volatilidad minima: la desviacion de    |
//| la ventana tiene que superar min_vol veces su propia MEDIANA en   |
//| las ultimas ventana_z barras.                                      |
//|                                                                  |
//| LA MEDIANA ES DE LAS DESVIACIONES, CON LA BARRA ACTUAL            |
//|   std.rolling(ventana_z, min_periods=ventana_z).median(): las     |
//|   ventana_z ultimas desviaciones, todas validas, la actual        |
//|   incluida. Un FIFO de ventana_z entradas que guarda TODAS las     |
//|   barras que existen (-1 = desviacion NaN) y se empuja ANTES de   |
//|   leer la mediana. Ventana par: media de las dos centrales.       |
//|   El FIFO es estado: se llena en Calentar() desde InpDesde.        |
//|                                                                  |
//| LAS ENTRADAS SON LA CONDICION CRUDA, NO LAS DE LA MAQUINA         |
//|   entradas = (z < -z_entrada) & vol, sin mirar la posicion; la    |
//|   maquina de estados solo fabrica las salidas, y al final         |
//|   `entradas & ~salidas` del MISMO lado. Medido: 1.933 entradas    |
//|   crudas para 140 aperturas; las que llegan con la posicion ya    |
//|   abierta las ignora el motor. La maquina y el motor pueden ir    |
//|   desfasados (la maquina sale y reentra en la misma barra; el     |
//|   motor cierra y abre en la siguiente), por eso aqui la maquina   |
//|   corre sola y Ejecutar() decide con las cuatro senales.          |
//|                                                                  |
//| LA MAQUINA RECORRE TODAS LAS BARRAS (sin `continue`): con z NaN   |
//| no sale por z, pero el contador avanza y hold_max cierra.         |
//|                                                                  |
//| Entrada larga y salida corta en la misma barra: 1 (medido); el    |
//| motor cierra la corta y no abre.                                  |
//|                                                                  |
//| ddof=1; entrada estricta, salida no estricta (z >= -z_salida),    |
//| vol no estricto (std >= min_vol * mediana).                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentanaZ  = 128;                   // ventana_z
input double   InpZEntrada  = 1.4299148231685415;    // z_entrada
input double   InpZSalida   = 0.020731656364363915;  // z_salida
input int      InpHoldMax   = 26;                    // hold_max
input double   InpMinVol    = 1.1487205269218157;    // min_vol
input string   InpSimboloB  = "MSFT_TESIS_1H";       // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int      posicion = 0;    // 0 plano, 1 largo el spread, -1 corto
int      dentro   = 0;    // barras en posicion, como barras_en_pos
datetime g_ultima = 0;    // ultima barra que ya paso por Paso()

//--- FIFO de las desviaciones de las ultimas InpVentanaZ barras (-1 = NaN).
double   g_desv[];
int      g_nd = 0;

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

void EmpujarDesv(const double v)
  {
   if(g_nd < InpVentanaZ)
     {
      ArrayResize(g_desv, g_nd + 1);
      g_desv[g_nd] = v; g_nd++;
      return;
     }
   for(int k = 1; k < g_nd; k++) g_desv[k - 1] = g_desv[k];
   g_desv[g_nd - 1] = v;
  }

//--- Mediana del FIFO; falso si no esta lleno o tiene alguna NaN
//--- (min_periods = ventana_z).
bool MedianaDesv(double &mediana)
  {
   if(g_nd < InpVentanaZ)
      return(false);
   double v[];
   ArrayResize(v, g_nd);
   for(int k = 0; k < g_nd; k++)
     {
      if(g_desv[k] < 0.0)
         return(false);
      v[k] = g_desv[k];
     }
   ArraySort(v);
   int m = g_nd / 2;
   mediana = (g_nd % 2 == 0) ? (v[m - 1] + v[m]) / 2.0 : v[m];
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
   bool hay_desv = MediaYDesv(desp, InpVentanaZ, media, desv) && Spread(desp, s);
   EmpujarDesv(hay_desv ? desv : -1.0);           // antes de leer la mediana

   bool   hay_z = hay_desv && desv > 0.0;         // std.replace(0, NaN) solo en z
   double z     = hay_z ? (s - media) / desv : 0.0;

   double mediana = 0.0;
   bool vol = hay_desv && MedianaDesv(mediana) && desv >= InpMinVol * mediana;

   bool ent_l = hay_z && z < -InpZEntrada && vol;
   bool ent_c = hay_z && z > InpZEntrada && vol;

   //--- La maquina: primero la salida y despues, sin else, la entrada.
   if(posicion == 1)
     {
      dentro++;
      if((hay_z && z >= -InpZSalida) || dentro >= InpHoldMax)
        { xl = true; posicion = 0; dentro = 0; }
     }
   else if(posicion == -1)
     {
      dentro++;
      if((hay_z && z <= InpZSalida) || dentro >= InpHoldMax)
        { xs = true; posicion = 0; dentro = 0; }
     }
   if(posicion == 0)
     {
      if(ent_l)       { posicion = 1;  dentro = 0; }
      else if(ent_c)  { posicion = -1; dentro = 0; }
     }

   //--- Las entradas que salen son las crudas, menos la salida del mismo lado.
   el = ent_l && !xl;
   es = ent_c && !xs;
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
