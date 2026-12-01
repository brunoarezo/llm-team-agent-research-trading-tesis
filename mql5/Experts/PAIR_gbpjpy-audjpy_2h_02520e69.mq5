//+------------------------------------------------------------------+
//| PAIR_gbpjpy-audjpy_2h_02520e69.mq5                               |
//| Reversion del spread entre los dos yenes anglosajones con filtro |
//| de volatilidad sobre su mediana.                                 |
//|                                                                  |
//| LA MEDIANA DE SIGMA TIENE VENTANA PARCIAL                        |
//|   `sigma.rolling(500, min_periods=ventana).median()`: la ventana |
//|   es de 500 barras pero empieza a dar valor con 64, asi que      |
//|   durante 436 barras la mediana se calcula sobre MENOS de 500.   |
//|                                                                  |
//|   500 no es un parametro: esta fijo en el fuente.                |
//|                                                                  |
//| EL BUFFER DE SIGMAS SE RECONSTRUYE DESDE LA HISTORIA, NO SE      |
//| ACUMULA "AL PASAR"                                               |
//|   El tester adelanta el arranque para tener historia ("start     |
//|   time changed to 2018.01.13 to provide data at beginning"): su  |
//|   primer OnTick cae en la barra 108, no en la 0. Acumulando la   |
//|   sigma de cada barra procesada, el buffer arrancaba en la barra |
//|   107 mientras pandas ya tenia las sigmas desde la 63, y durante |
//|   las primeras ~500 barras la mediana salia de OTRO conjunto.    |
//|                                                                  |
//|   Medido: en 2018-01-23 10:00 Python abre corto con z = 2,648 y  |
//|   sigma 5,7e-5 por encima de su mediana (123 sigmas, desde la    |
//|   barra 63); con el buffer desde la 107 la mediana sube a 0,0038 |
//|   y el filtro tumba la entrada; el port abria 15 barras despues  |
//|   (2018-01-24 16:00). Una de 157 aperturas, 99,36%. Simulando en |
//|   Python el buffer desde la 107 se reproducen EXACTAMENTE las    |
//|   157 aperturas de MT5.                                          |
//|                                                                  |
//|   Por eso, si el buffer no termina en la barra anterior a la que |
//|   se procesa -primer OnTick o cualquier hueco-, se rehace desde  |
//|   las 500 barras de historia del grafico, que el tester SI tiene |
//|   cargadas. Es la misma razon por la que `7ad026a0` recalcula su |
//|   percentil sobre la ventana de cada barra.                      |
//|                                                                  |
//| UN z INVALIDO *SI* AVANZA EL CONTADOR                            |
//|   `if isnan(zi): if posicion != 0: barras += 1; continue`. Su    |
//|   hermano `7ad026a0`, del mismo par invertido y el mismo         |
//|   timeframe, hace lo contrario: salta sin tocar el contador.     |
//|   Copiar la conducta de uno en el otro corre el plazo de mas o   |
//|   de menos y no da ningun error.                                 |
//|                                                                  |
//| ddof=1: `std()` sin argumento divide por V-1. El otro usa ddof=0.|
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana  = 64;                 // ventana
input double   InpEntryZ   = 2.452312449634041;  // entry_z
input double   InpExitZ    = 1.289739330198483;  // exit_z
input int      InpHoldMax  = 19;                 // hold_max
input string   InpSimboloB = "AUDJPY_TESIS_2H";  // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define VENTANA_MEDIANA 500

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

//--- Sigmas validas de las ultimas VENTANA_MEDIANA barras, la mas reciente
//--- al final. `g_ultima` es la hora de la ultima barra que entro (valida o
//--- no): si no coincide con la barra anterior, el buffer no representa la
//--- ventana de pandas y se rehace desde la historia.
double   g_sigma[];
int      g_ns     = 0;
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

//--- Media y desviacion de la ventana de `n` barras que TERMINA en `desp`.
bool MediaYDesv(const int desp, const int n, const int ddof,
                double &media, double &desv)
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
   desv = MathSqrt(sc / (n - ddof));
   return(true);
  }

void EmpujarSigma(const double v)
  {
   if(g_ns < VENTANA_MEDIANA)
     {
      ArrayResize(g_sigma, g_ns + 1);
      g_sigma[g_ns] = v; g_ns++;
      return;
     }
   for(int k = 1; k < g_ns; k++) g_sigma[k - 1] = g_sigma[k];
   g_sigma[g_ns - 1] = v;
  }

//--- Rehace el buffer con las sigmas de las barras desp = 500..2, en orden
//--- cronologico. Las que no tienen 64 barras detras (las NaN de pandas)
//--- no entran, igual que no cuentan para `min_periods`. La barra desp = 1
//--- la empuja OnTick, como siempre.
void ReconstruirSigmas(void)
  {
   ArrayResize(g_sigma, 0);
   g_ns = 0;
   for(int d = VENTANA_MEDIANA; d >= 2; d--)
     {
      double m = 0.0, s = 0.0;
      if(MediaYDesv(d, InpVentana, 1, m, s) && s > 0.0)
         EmpujarSigma(s);
     }
  }

double MedianaSigma(void)
  {
   double v[];
   ArrayResize(v, g_ns);
   ArrayCopy(v, g_sigma, 0, 0, g_ns);
   ArraySort(v);
   int m = g_ns / 2;
   return((g_ns % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- Ver la cabecera: el buffer tiene que ser la ventana de ESTA barra.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      ReconstruirSigmas();
   g_ultima = iTime(_Symbol, _Period, 1);

   double media = 0.0, sigma = 0.0, s1 = 0.0;
   bool hay = MediaYDesv(1, InpVentana, 1, media, sigma) && sigma > 0.0
              && Spread(1, s1);

   if(hay)
      EmpujarSigma(sigma);

   if(!hay)
     {
      //--- z invalido: el contador SI avanza. Ver la cabecera.
      if(posicion != 0)
         dentro++;
      return;
     }

   double z = (s1 - media) / sigma;
   bool vol_ok = (g_ns >= InpVentana) && (sigma > MedianaSigma());

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(vol_ok && z < -InpEntryZ)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(vol_ok && z > InpEntryZ)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpExitZ || dentro >= InpHoldMax)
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
