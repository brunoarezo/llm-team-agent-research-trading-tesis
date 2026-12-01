//+------------------------------------------------------------------+
//| PAIR_eurusd-gbpusd_4h_c4d4fc2d.mq5                               |
//| Reversion del spread euro-dolar frente a libra-dolar por z-score |
//| del log-cociente con ventana larga y salida por reversion o      |
//| plazo.                                                           |
//|                                                                  |
//| SIN DESPLAZAMIENTO: LA SENAL ES LA DE LA BARRA QUE CIERRA        |
//|   El fuente no usa shift: el z de la barra i decide en la barra  |
//|   i. En MQL5 se lee en el indice 1, la ultima barra cerrada, y   |
//|   la ventana de 130 termina ahi.                                 |
//|                                                                  |
//| ddof=0 Y desviacion CERO ES z INVALIDO                           |
//|   `std(ddof=0)` divide por V, no por V-1 -- al reves que la      |
//|   mayoria de los pares. Y `desviacion.replace(0.0, nan)` hace    |
//|   que una ventana plana no de senal en vez de dar infinito.      |
//|                                                                  |
//| UNA BARRA INVALIDA CUENTA PLAZO PERO NO PUEDE SALIR              |
//|   `barras = barras + 1 if posicion != 0 else 0` y despues        |
//|   `continue`: el contador avanza pero la comprobacion de         |
//|   barras_max queda para la siguiente barra valida. Con `>=` esa  |
//|   salida diferida igual dispara, solo que mas tarde.             |
//|                                                                  |
//| ENTRADA Y SALIDA NUNCA CAEN EN LA MISMA BARRA                    |
//|   El fuente es un if/elif sobre `posicion`: o entra o sale.      |
//|   Medido en Python sobre las 12.812 barras intersecadas:         |
//|   187 entradas, 186 salidas, 0 barras con las dos. No hace       |
//|   falta la guarda de conflicto.                                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana       = 130;                // ventana
input double   InpUmbralZ       = 1.7088770158711;    // umbral_z
input double   InpUmbralSalida  = 0.8030253085229423; // umbral_salida
input int      InpBarrasMax     = 100;                // barras_max
input string   InpSimboloB      = "GBPUSD_TESIS_4H";  // segunda pata
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: posicion / barras_en_posicion.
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
   if(!MediaYDesv(desp, InpVentana, 0, media, desv) || desv <= 0.0)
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

   double z = 0.0;
   if(!ZEn(1, z))
     {
      //--- NaN: el contador avanza si hay posicion y se salta la barra.
      if(posicion != 0) dentro++;
      else              dentro = 0;
      return;
     }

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
      if(MathAbs(z) < InpUmbralSalida || dentro >= InpBarrasMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   if(salida)         arnes.Cerrar();
   if(entrada_larga)  arnes.AbrirSpread(true);
   if(entrada_corta)  arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
