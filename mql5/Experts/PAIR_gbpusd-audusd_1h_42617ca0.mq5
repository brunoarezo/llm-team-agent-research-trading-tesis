//+------------------------------------------------------------------+
//| PAIR_gbpusd-audusd_1h_42617ca0.mq5                               |
//| Reversion del spread libra-dolar frente a aussie-dolar en 1h por |
//| z-score del log-cociente, con salida por cruce de la media o por |
//| plazo maximo.                                                    |
//|                                                                  |
//| SIN DESPLAZAMIENTO                                               |
//|   El fuente no usa shift: el z de la barra i decide en la barra  |
//|   i. En MQL5 se lee en el indice 1, la ultima barra cerrada, con |
//|   la ventana de 140 terminando ahi. ddof=1 (`std()` pelado).     |
//|                                                                  |
//| UNA BARRA INVALIDA NO CUENTA PLAZO                               |
//|   `if np.isnan(zi): continue` -- sin tocar `barras_en_pos`. Es   |
//|   lo contrario de lo que hace `c4d4fc2d`, que la cuenta. Copiar  |
//|   una conducta en la otra corre el plazo y no da ningun error.   |
//|                                                                  |
//| SALIDA CON DESIGUALDAD ESTRICTA                                  |
//|   `abs(zi) < umbral_salida` y `barras_en_pos >= hold_max`. Con   |
//|   hold_max = 152 en 1h, el plazo son mas de seis dias de reloj.  |
//|                                                                  |
//| ENTRADA Y SALIDA NUNCA CAEN EN LA MISMA BARRA                    |
//|   Es un if/elif sobre `posicion`. Medido en Python sobre las     |
//|   51.217 barras intersecadas: 312 entradas, 311 salidas, 0       |
//|   barras con las dos. No hace falta la guarda de conflicto.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana      = 140;                 // ventana
input double   InpUmbralZ      = 2.3681274114775896;  // umbral_z
input double   InpUmbralSalida = 0.2872622659663047;  // umbral_salida
input int      InpHoldMax      = 152;                 // hold_max
input string   InpSimboloB     = "AUDUSD_TESIS_1H";   // segunda pata
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: posicion / barras_en_pos.
int posicion = 0;
int dentro   = 0;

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

//--- z-score de la barra `desp`. Falso = NaN (ventana incompleta o desv 0).
bool ZEn(const int desp, double &z)
  {
   double media = 0.0, desv = 0.0, s = 0.0;
   if(!MediaYDesv(desp, InpVentana, 1, media, desv) || desv <= 0.0)
      return(false);
   if(!Spread(desp, s))
      return(false);
   z = (s - media) / desv;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- NaN: se salta la barra SIN tocar el contador. Ver la cabecera.
   double z = 0.0;
   if(!ZEn(1, z))
      return;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z < -InpUmbralZ)
        { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpUmbralZ)
        { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpUmbralSalida || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   if(salida)         arnes.Cerrar();
   if(entrada_larga)  arnes.AbrirSpread(true);
   if(entrada_corta)  arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
