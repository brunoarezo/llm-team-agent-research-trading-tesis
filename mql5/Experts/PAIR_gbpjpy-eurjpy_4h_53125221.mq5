//+------------------------------------------------------------------+
//| PAIR_gbpjpy-eurjpy_4h_53125221.mq5                               |
//| Reversion del log-spread GBPJPY/EURJPY, con stop por z y filtro  |
//| de "ventana viva".                                                |
//|                                                                  |
//| EL FILTRO QUE OBLIGA A RECORRER TODA LA HISTORIA                 |
//|   `desv.expanding(min_periods=110).quantile(0.20)`: en cada barra |
//|   el percentil 20 de TODAS las desviaciones vistas hasta          |
//|   entonces. No es una ventana movil — la historia solo crece, y   |
//|   el valor del filtro en 2024 depende de lo que paso en 2018.     |
//|                                                                  |
//| POR QUE HAY RELLENO INICIAL                                       |
//|   El tester adelanta el arranque para dar historia, asi que el EA |
//|   no empieza a recibir barras en la primera de la serie. En los   |
//|   otros ports eso cuesta unas señales al principio y              |
//|   `inicio_efectivo` las descuenta.                                 |
//|                                                                   |
//|   Aqui NO alcanza con descontarlas: si la historia de             |
//|   desviaciones arranca tarde, el percentil es OTRO para siempre y |
//|   el port divergiria en toda la serie. Por eso la primera barra   |
//|   reconstruye la historia completa desde la mas antigua           |
//|   disponible.                                                      |
//|                                                                   |
//| Y POR QUE EL SPREAD SE GUARDA EN VEZ DE RECALCULARSE              |
//|   Reconstruir las 12.812 barras en CADA barra son ~164 millones   |
//|   de busquedas por marca de tiempo. Ya paso con la EMA de 1.000   |
//|   barras del Nikkei: el tester no fallaba, devolvia cero          |
//|   operaciones. Aqui el spread se calcula una vez y despues crece  |
//|   de uno en uno.                                                   |
//|                                                                   |
//| pandas INTERPOLA EL PERCENTIL                                     |
//|   `quantile(0.20)` con interpolacion lineal: la posicion es       |
//|   0,20*(n-1) y el valor sale de interpolar entre los dos vecinos. |
//|   Coger el elemento `int(0.2*n)` daria otro numero casi siempre.  |
//|                                                                   |
//| ddof=1 CON shift(1): la ventana termina UNA barra antes.         |
//|                                                                   |
//| EL STOP TIENE SIGNO                                               |
//|   El largo sale si `z < -z_stop` y el corto si `z > z_stop`: el   |
//|   stop dispara cuando el spread se aleja MAS en el sentido que ya |
//|   iba en contra. No es `abs(z) > z_stop`.                          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana   = 110;                  // ventana
input double   InpZEntrada  = 1.0442212375072533;   // z_entrada
input double   InpZSalida   = 0.7626854396924959;   // z_salida
input double   InpZStop     = 3.0382917837562244;   // z_stop
input int      InpHoldMax   = 40;                   // hold_max
input string   InpSimboloB  = "EURJPY_TESIS_4H";
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

//--- Log-spread en orden cronologico; g_s[g_ns-1] es la barra 1.
double g_s[];
int    g_ns = 0;
bool   g_iniciado = false;

//--- Historia de desviaciones, SIEMPRE ordenada de menor a mayor.
double g_orden[];
int    g_n = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Log-spread de una barra.
bool SpreadDe(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0)
      return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb))
      return(false);
   salida = MathLog(ca) - MathLog(cb);
   return(true);
  }

//--- Media y desviacion ddof=1 de g_s[ini .. ini+V-1].
void MediaDesv(const int ini, double &media, double &desv)
  {
   double suma = 0.0;
   for(int k = 0; k < InpVentana; k++)
      suma += g_s[ini + k];
   media = suma / InpVentana;
   double sc = 0.0;
   for(int k = 0; k < InpVentana; k++)
      sc += (g_s[ini + k] - media) * (g_s[ini + k] - media);
   desv = MathSqrt(sc / (InpVentana - 1));
  }

//--- Inserta manteniendo el orden. La historia solo crece.
void Insertar(const double valor)
  {
   ArrayResize(g_orden, g_n + 1);
   int p = g_n;
   while(p > 0 && g_orden[p - 1] > valor)
     {
      g_orden[p] = g_orden[p - 1];
      p--;
     }
   g_orden[p] = valor;
   g_n++;
  }

//--- Percentil 20 con la interpolacion lineal de pandas.
double PercentilBajo(void)
  {
   double pos = 0.20 * (g_n - 1);
   int lo = (int)MathFloor(pos);
   int hi = (int)MathCeil(pos);
   return(g_orden[lo] + (g_orden[hi] - g_orden[lo]) * (pos - lo));
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_iniciado)
     {
      int n = Bars(_Symbol, _Period) - 1;      // la barra 0 se esta formando
      if(n < InpVentana + 1)
         return;
      ArrayResize(g_s, n);
      for(int k = 0; k < n; k++)
         if(!SpreadDe(n - k, g_s[k]))
            return;                            // sin historia completa no arranca
      g_ns = n;

      //--- Toda la historia de desviaciones ANTERIOR a la barra actual.
      //--- La desviacion del indice j sale de la ventana que termina en j-1.
      for(int j = InpVentana; j < n - 1; j++)
        {
         double m0, d0;
         MediaDesv(j - InpVentana, m0, d0);
         if(d0 > 0.0)
            Insertar(d0);
        }
      g_iniciado = true;
     }
   else
     {
      double v = 0.0;
      //--- Si la barra de B no aparece, esta barra no existe para la
      //--- estrategia: no se inventa un valor ni se repite el anterior.
      if(!SpreadDe(1, v))
         return;
      ArrayResize(g_s, g_ns + 1);
      g_s[g_ns] = v;
      g_ns++;
     }

   if(g_ns < InpVentana + 1)
      return;

   double media, desv;
   MediaDesv(g_ns - 1 - InpVentana, media, desv);

   bool ok = false;
   double z = 0.0;
   if(desv > 0.0)
     {
      Insertar(desv);
      z = (g_s[g_ns - 1] - media) / desv;
      //--- min_periods=110 cuenta OBSERVACIONES, no barras.
      if(g_n >= InpVentana)
         ok = (desv > PercentilBajo());
     }

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(ok && z < -InpZEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(ok && z > InpZEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      bool salir = false;
      if(ok && MathAbs(z) < InpZSalida)               salir = true;
      else if(ok && posicion == 1 && z < -InpZStop)   salir = true;
      else if(ok && posicion == -1 && z >  InpZStop)  salir = true;
      else if(dentro >= InpHoldMax)                   salir = true;
      if(salir)
        { salida = true; posicion = 0; dentro = 0; }
     }

   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
