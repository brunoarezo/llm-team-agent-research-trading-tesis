//+------------------------------------------------------------------+
//| PAIR_msft-amzn_4h_d04c6650.mq5                                   |
//| Reversion del spread msft-amzn por z-score del log-spread         |
//| (log a - log b), con filtro de REGIMEN: la desviacion de la       |
//| ventana no puede pasar su percentil vol_percentil de TODA la      |
//| historia anterior.                                                 |
//|                                                                  |
//| EL PERCENTIL ES EXPANDING, DESDE LA PRIMERA BARRA                 |
//|   desvio.expanding(min_periods=z_ventana).quantile(vol_percentil),|
//|   interpolacion lineal, sobre todas las desviaciones validas      |
//|   vistas hasta la barra actual INCLUIDA. min_periods cuenta       |
//|   validas, no barras. Se lleva un arreglo ORDENADO de todas las   |
//|   desviaciones desde InpDesde (insercion; ~4.300 en 4h), que es   |
//|   estado y se llena en Calentar(). La desviacion cero cuenta: el  |
//|   reemplazo por NaN solo aplica al z.                             |
//|                                                                  |
//| EL FILTRO SOLO BLOQUEA LA ENTRADA                                 |
//|   regimen_ok = desvio <= percentil (NaN -> False).                |
//|                                                                  |
//| LA MAQUINA RECORRE TODAS LAS BARRAS (sin `continue`): con z NaN   |
//| no entra ni sale por z, pero el contador avanza y hold_max        |
//| cierra. Largo sale con z >= -z_salida, corto con z <= z_salida.   |
//|                                                                  |
//| EL ESTADO SE CALIENTA                                             |
//|   Con z_ventana 33 en 4h de acciones (dos barras por dia), el     |
//|   arranque desplazado del tester cae hacia la barra 100: medido   |
//|   en Python, la primera apertura (barra 87) cae antes y CRUZA el  |
//|   arranque. Y sin Calentar() el percentil empezaria en el         |
//|   arranque en vez de en la primera barra.                         |
//|                                                                  |
//| EL MOTOR SE APLICA APARTE DE LA MAQUINA DE ESTADOS (Ejecutar).    |
//| Entrada y salida en la misma barra: 0 (medido).                   |
//|                                                                  |
//| ddof=1, entrada estricta, salida no estricta.                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpZVentana     = 33;                    // z_ventana
input double   InpZEntrada     = 1.8353552222676432;    // z_entrada
input double   InpZSalida      = 0.09407280720357743;   // z_salida
input int      InpHoldMax      = 36;                    // hold_max
input double   InpVolPercentil = 0.8232243157460868;    // vol_percentil
input string   InpSimboloB     = "AMZN_TESIS_4H";       // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int      posicion = 0;    // 0 plano, 1 largo el spread, -1 corto
int      dentro   = 0;    // barras en posicion, como barras_en_pos
datetime g_ultima = 0;    // ultima barra que ya paso por Paso()

//--- Todas las desviaciones validas desde InpDesde, ORDENADAS de menor a mayor.
double   g_ord[];
int      g_no = 0;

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

//--- Inserta `v` en su lugar del arreglo ordenado.
void InsertarDesv(const double v)
  {
   ArrayResize(g_ord, g_no + 1);
   int k = g_no;
   while(k > 0 && g_ord[k - 1] > v)
     {
      g_ord[k] = g_ord[k - 1];
      k--;
     }
   g_ord[k] = v;
   g_no++;
  }

//--- quantile(q) con interpolacion lineal, como pandas:
//--- pos = q * (n - 1), v[piso] + (v[techo] - v[piso]) * (pos - piso).
bool PercentilDesv(double &salida)
  {
   if(g_no < InpZVentana)
      return(false);                    // min_periods: validas, no barras
   double pos  = InpVolPercentil * (g_no - 1);
   int    piso = (int)MathFloor(pos);
   int    tech = (piso + 1 < g_no) ? piso + 1 : piso;
   salida = g_ord[piso] + (g_ord[tech] - g_ord[piso]) * (pos - piso);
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
   bool hay_desv = MediaYDesv(desp, InpZVentana, media, desv) && Spread(desp, s);
   if(hay_desv)
      InsertarDesv(desv);                         // antes de leer el percentil

   bool   valido = hay_desv && desv > 0.0;         // std.replace(0, NaN) solo en z
   double z      = valido ? (s - media) / desv : 0.0;

   double percentil = 0.0;
   bool regimen_ok = hay_desv && PercentilDesv(percentil) && desv <= percentil;

   if(posicion == 0)
     {
      if(valido && regimen_ok)
        {
         if(z < -InpZEntrada)      { el = true; posicion = 1;  dentro = 0; }
         else if(z > InpZEntrada)  { es = true; posicion = -1; dentro = 0; }
        }
     }
   else if(posicion == 1)
     {
      dentro++;
      if((valido && z >= -InpZSalida) || dentro >= InpHoldMax)
        { xl = true; posicion = 0; dentro = 0; }
     }
   else
     {
      dentro++;
      if((valido && z <= InpZSalida) || dentro >= InpHoldMax)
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
