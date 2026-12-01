//+------------------------------------------------------------------+
//| PAIR_audjpy-gbpjpy_2h_7ad026a0.mq5                               |
//| Reversion del spread entre los dos yenes del bloque commodity,   |
//| con filtro de percentil de volatilidad.                          |
//|                                                                  |
//| EL FILTRO ES UN RANGO PERCENTIL, NO UN UMBRAL                    |
//|   `desv.rolling(ventana).apply(lambda x: (x < x[-1]).sum() /     |
//|   len(x) * 100)`: que porcentaje de las 71 desviaciones          |
//|   anteriores es MENOR que la actual. Exige estar por encima del  |
//|   percentil 24, o sea que la volatilidad no este en su cola      |
//|   baja.                                                          |
//|                                                                  |
//|   Tres detalles que lo hacen facil de portar mal: la comparacion |
//|   es ESTRICTA (`<`, no `<=`), el divisor es la ventana COMPLETA, |
//|   y la propia observacion entra en la ventana. Y como la         |
//|   desviacion ya necesita 71 barras, el percentil no existe hasta |
//|   la barra 141.                                                  |
//|                                                                  |
//| ddof=0: `std(ddof=0)` divide por V.                              |
//|                                                                  |
//| UN z INVALIDO NO TOCA EL CONTADOR: el fuente hace `continue`     |
//|   antes de incrementar. Su hermano `02520e69` hace lo contrario. |
//|                                                                  |
//| La pata B se lee con iBarShift por marca de tiempo exacta.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana        = 71;                  // ventana
input double   InpUmbralEntrada  = 1.9512982968010526;  // umbral_entrada
input double   InpUmbralSalida   = 0.4915356764967156;  // umbral_salida
input int      InpHoldMax        = 112;                 // hold_max
input double   InpPercentilVolMin = 24.291587627473568; // percentil_vol_min
input string   InpSimboloB       = "GBPJPY_TESIS_2H";   // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double media = 0.0, desv = 0.0, s1 = 0.0;
   if(!MediaYDesv(1, InpVentana, 0, media, desv) || desv <= 0.0)
      return;                         // z NaN: la barra se salta entera
   if(!Spread(1, s1))
      return;
   double z = (s1 - media) / desv;

   //--- Rango percentil de la desviacion actual entre las `ventana` ultimas.
   //--- Se recalculan aqui en vez de acumularlas: la ventana de la barra k
   //--- tiene que ser la SUYA, no la que hubiera al pasar por ella.
   int menores = 0;
   bool hay_rango = true;
   for(int k = 0; k < InpVentana && hay_rango; k++)
     {
      double m2 = 0.0, d2 = 0.0;
      if(!MediaYDesv(1 + k, InpVentana, 0, m2, d2)) hay_rango = false;
      else if(d2 < desv) menores++;   // comparacion ESTRICTA
     }
   //--- La propia observacion esta dentro y nunca es menor que si misma.
   bool vol_ok = hay_rango
                 && ((double)menores / InpVentana * 100.0) >= InpPercentilVolMin;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(vol_ok && z < -InpUmbralEntrada)
        { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(vol_ok && z > InpUmbralEntrada)
        { entrada_corta = true; posicion = -1; dentro = 0; }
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
