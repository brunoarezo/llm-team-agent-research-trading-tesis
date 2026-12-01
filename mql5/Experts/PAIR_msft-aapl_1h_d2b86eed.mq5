//+------------------------------------------------------------------+
//| PAIR_msft-aapl_1h_d2b86eed.mq5                                   |
//| Reversion del spread msft-aapl por z-score, con filtro de        |
//| dispersion minima contra una mediana de ventana parcial.          |
//|                                                                  |
//| LA MEDIANA TIENE VENTANA 500 FIJA PERO min_periods = ventana     |
//|   `desviacion.rolling(window=500, min_periods=ventana).median()`:|
//|   500 NO es un parametro, esta fijo en el fuente. Con            |
//|   min_periods menor que la ventana, la mediana ya da valor desde |
//|   que hay `ventana` desviaciones validas, sobre MENOS de 500 -   |
//|   crece hasta 500 y despues es una ventana movil de verdad.       |
//|   Igual que en `PAIR_gbpjpy-audjpy_2h_02520e69`.                  |
//|                                                                  |
//| LA MEDIANA INCLUYE LA BARRA ACTUAL, SIN SHIFT                     |
//|   La desviacion se empuja al FIFO ANTES de leer la mediana.       |
//|                                                                  |
//| UNA BARRA CON z INVALIDO NO CUENTA NADA                           |
//|   `if not valid_vals[i]: continue` esta ANTES de tocar la        |
//|   posicion: a diferencia de otros pares de la tanda, aqui ni      |
//|   siquiera el hold_max avanza en una barra sin z.                 |
//|                                                                  |
//| EL FILTRO DE DISPERSION SOLO BLOQUEA LA ENTRADA                   |
//|   La salida (`neutra`) no depende de `desv_valida`.                |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                  |
//|                                                                  |
//| ddof=1, umbrales estrictos.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

#define VENTANA_MEDIANA 500

input int      InpVentana       = 104;                  // ventana
input double   InpUmbralEntrada = 1.9837445001502045;   // umbral_entrada
input double   InpUmbralSalida  = 0.8777941677875487;   // umbral_salida
input int      InpHoldMax       = 79;                   // hold_max
input double   InpDesvMinMult   = 0.3557740308834783;   // desv_min_mult
input string   InpSimboloB      = "AAPL_TESIS_1H";       // segunda pata
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

//--- FIFO de desviaciones validas, hasta VENTANA_MEDIANA entradas.
double   g_desv[];
int      g_nd     = 0;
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
   if(g_nd < VENTANA_MEDIANA)
     {
      ArrayResize(g_desv, g_nd + 1);
      g_desv[g_nd] = v; g_nd++;
      return;
     }
   for(int k = 1; k < g_nd; k++) g_desv[k - 1] = g_desv[k];
   g_desv[g_nd - 1] = v;
  }

double MedianaDesv(void)
  {
   double v[];
   ArrayResize(v, g_nd);
   ArrayCopy(v, g_desv, 0, 0, g_nd);
   ArraySort(v);
   int m = g_nd / 2;
   return((g_nd % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]));
  }

//--- Un paso del fuente sobre la barra `desp`. Si `aplicar`, empuja la
//--- desviacion al FIFO ANTES de leer la mediana (ver cabecera).
bool PasoIndicadores(const int desp, const bool aplicar, double &z, bool &desv_valida)
  {
   double media = 0.0, desv = 0.0, s1 = 0.0;
   bool hay = MediaYDesv(desp, InpVentana, media, desv) && desv > 0.0
              && Spread(desp, s1);
   if(aplicar && hay)
      EmpujarDesv(desv);

   desv_valida = false;
   if(!hay)
      return(false);
   z = (s1 - media) / desv;
   if(g_nd >= InpVentana)
      desv_valida = (desv > (InpDesvMinMult * MedianaDesv()));
   return(true);
  }

//--- Rehace el buffer de desviaciones desde la historia.
void Reconstruir(void)
  {
   ArrayResize(g_desv, 0);
   g_nd = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;

   for(int d = viejo; d >= 2; d--)
     {
      double z = 0.0; bool dv = false;
      PasoIndicadores(d, true, z, dv);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   double z = 0.0; bool desv_valida = false;
   bool hay_z = PasoIndicadores(1, true, z, desv_valida);

   if(!hay_z)
      return;                           // z invalido: la barra no cuenta nada

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(desv_valida && z < -InpUmbralEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(desv_valida && z > InpUmbralEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpUmbralSalida || dentro >= InpHoldMax)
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
