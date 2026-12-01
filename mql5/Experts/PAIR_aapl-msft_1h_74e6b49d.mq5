//+------------------------------------------------------------------+
//| PAIR_aapl-msft_1h_74e6b49d.mq5                                   |
//| Reversion del spread aapl-msft por z-score con filtro de regimen |
//| de volatilidad: la sigma no puede superar k_max veces su propia  |
//| mediana movil.                                                   |
//|                                                                  |
//| LA MEDIANA DE SIGMA INCLUYE LA BARRA ACTUAL                      |
//|   `std_spread.rolling(n_z*4).median()` no tiene shift: la sigma  |
//|   de la barra se empuja al buffer ANTES de leer la mediana, al   |
//|   reves que en los pares con `sigma.shift(1).expanding()`.       |
//|                                                                  |
//| LA VENTANA DE LA MEDIANA ES n_z*4, NO UNA CONSTANTE               |
//|   Depende del parametro optimizado: se calcula una vez en        |
//|   OnInit. min_periods es igual a esa misma ventana (todo o       |
//|   nada), asi que basta un FIFO que solo guarde sigmas validas:    |
//|   una vez pasado el calentamiento ya no vuelven a ser NaN.        |
//|                                                                  |
//| EL PLAZO AVANZA AUNQUE z SEA INVALIDO                            |
//|   `bars_in_pos += 1` esta FUERA de la comprobacion de validez; la |
//|   salida por z solo se evalua si z es valido, pero el hold_max   |
//|   cuenta todas las barras por igual (al reves que en la entrada, |
//|   que exige z y regimen validos).                                |
//|                                                                  |
//| SIN CONFLICTOS: la entrada solo se evalua con posicion == 0 y la |
//| salida solo con posicion != 0, ramas excluyentes del bucle       |
//| original. Los conf_* del catalogo dan 0 para esta estrategia.    |
//|                                                                  |
//| ddof=1 en media y desviacion.                                    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpNZ       = 108;                  // n_z
input double   InpZIn      = 2.1250238361773546;   // z_in
input double   InpZOut     = 0.7930758419073196;   // z_out
input int      InpHoldMax  = 49;                   // hold_max
input double   InpKMax     = 2.0432768912072836;   // k_max
input string   InpSimboloB = "MSFT_TESIS_1H";       // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: posicion / barras dentro.
int posicion = 0;
int dentro   = 0;

//--- Ventana de la mediana (n_z*4) y el FIFO de sigmas validas.
int      g_vol_window = 0;
double   g_std[];
int      g_ns     = 0;
datetime g_ultima = 0;

int OnInit()
  {
   g_vol_window = InpNZ * 4;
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

void EmpujarStd(const double v)
  {
   if(g_ns < g_vol_window)
     {
      ArrayResize(g_std, g_ns + 1);
      g_std[g_ns] = v; g_ns++;
      return;
     }
   for(int k = 1; k < g_ns; k++) g_std[k - 1] = g_std[k];
   g_std[g_ns - 1] = v;
  }

double MedianaStd(void)
  {
   double v[];
   ArrayResize(v, g_ns);
   ArrayCopy(v, g_std, 0, 0, g_ns);
   ArraySort(v);
   int m = g_ns / 2;
   return((g_ns % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]));
  }

//--- Un paso del fuente sobre la barra `desp`. Si `aplicar`, tambien empuja
//--- la sigma al buffer ANTES de leer la mediana (ver cabecera: sin shift).
bool PasoIndicadores(const int desp, const bool aplicar, double &z, bool &regime_ok)
  {
   double media = 0.0, sigma = 0.0, s1 = 0.0;
   bool hay = MediaYDesv(desp, InpNZ, 1, media, sigma) && sigma > 0.0
              && Spread(desp, s1);
   if(aplicar && hay)
      EmpujarStd(sigma);

   regime_ok = false;
   if(!hay)
      return(false);
   z = (s1 - media) / sigma;
   if(g_ns >= g_vol_window)
     {
      double mediana  = MedianaStd();
      double vol_ratio = sigma / mediana;
      regime_ok = (vol_ratio <= InpKMax);
     }
   return(true);
  }

//--- Rehace el buffer de sigmas desde la historia. No toca posicion/dentro:
//--- esos avanzan solo con los OnTick reales, igual que en los demas pares.
void Reconstruir(void)
  {
   ArrayResize(g_std, 0);
   g_ns = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;

   for(int d = viejo; d >= 2; d--)
     {
      double z = 0.0; bool rok = false;
      PasoIndicadores(d, true, z, rok);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   double z = 0.0; bool regime_ok = false;
   bool hay_z = PasoIndicadores(1, true, z, regime_ok);

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(hay_z && regime_ok)
        {
         if(z < -InpZIn)      { entrada_larga = true; posicion = 1;  dentro = 0; }
         else if(z > InpZIn)  { entrada_corta = true; posicion = -1; dentro = 0; }
        }
     }
   else
     {
      //--- El plazo avanza siempre, valido o no. Ver la cabecera.
      dentro++;
      bool debe_salir = (hay_z && MathAbs(z) < InpZOut) || dentro >= InpHoldMax;
      if(debe_salir)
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
