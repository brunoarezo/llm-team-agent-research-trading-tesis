//+------------------------------------------------------------------+
//| PAIR_msft-amzn_1h_86c38097.mq5                                   |
//| Reversion del spread msft-amzn por z-score simple del            |
//| log-spread, sin filtros adicionales.                              |
//|                                                                  |
//| UNA BARRA INVALIDA NO CUENTA NADA                                 |
//|   `if np.isnan(zi): continue` salta la barra entera antes de     |
//|   tocar la posicion o el contador de barras.                      |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                  |
//|                                                                  |
//| ddof=1, umbrales estrictos.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana         = 175;                  // ventana
input double   InpUmbralZEntrada  = 1.4537914540390313;   // umbral_z_entrada
input double   InpUmbralZSalida   = 0.8936266094371754;   // umbral_z_salida
input int      InpHoldMax         = 74;                   // hold_max
input string   InpSimboloB        = "AMZN_TESIS_1H";       // segunda pata
input string   InpSalida          = "trades_mt5.csv";
input datetime InpDesde           = D'2018.01.01';
input datetime InpHasta           = D'2026.05.09';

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

//--- Media y desviacion (ddof=1) de la ventana que TERMINA en `desp`.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double media = 0.0, desv = 0.0, s1 = 0.0;
   bool hay_z = MediaYDesv(1, InpVentana, media, desv) && desv > 0.0 && Spread(1, s1);
   if(!hay_z)
      return;                           // z invalido: la barra no cuenta nada

   double z = (s1 - media) / desv;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z < -InpUmbralZEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpUmbralZEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpUmbralZSalida || dentro >= InpHoldMax)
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
