//+------------------------------------------------------------------+
//| PAIR_aapl-msft_1h_ffff22a7.mq5                                   |
//| Reversion del spread aapl-msft por z-score del cociente          |
//| logaritmico, evaluado con un retraso de una barra completo.      |
//|                                                                  |
//| TODO EL z ESTA DESPLAZADO UNA BARRA                               |
//|   El fuente usa `r.shift(1)` para el ratio y                     |
//|   `media.shift(1)`/`desv.shift(1)` para la ventana: el z que se  |
//|   evalua en la barra i es el z SIN desplazar de la barra i-1. El |
//|   port replica esto leyendo todo (ratio, media, desviacion) en   |
//|   el desplazamiento 2 en vez del 1 -no hace falta ningun buffer, |
//|   el desplazamiento extra ES el shift.                           |
//|                                                                  |
//| SIN FILTRO DE REGIMEN Y SIN GUARDA DE PLAZO INVALIDO              |
//|   A diferencia de otros pares de esta misma tanda, aqui no hay   |
//|   `continue`: el contador de barras en posicion avanza siempre,  |
//|   y la salida/entrada ya llevan la validez de z incorporada en   |
//|   las mascaras booleanas del fuente (NaN nunca cumple `<`/`>`).   |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                 |
//|                                                                  |
//| ddof=1, umbrales estrictos (`<`, `>`).                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana          = 113;                 // ventana
input double   InpUmbralZEntrada   = 2.2380608682063396;  // umbral_z_entrada
input double   InpUmbralZSalida    = 0.8652434226018956;  // umbral_z_salida
input int      InpHoldMax          = 73;                  // hold_max
input string   InpSimboloB         = "MSFT_TESIS_1H";      // segunda pata
input string   InpSalida           = "trades_mt5.csv";
input datetime InpDesde            = D'2018.01.01';
input datetime InpHasta            = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Log-ratio de la barra `desp`. La pata B se lee por marca de tiempo.
bool Ratio(const int desp, double &salida)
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
   double r[];
   ArrayResize(r, n);
   for(int k = 0; k < n; k++)
      if(!Ratio(desp + n - 1 - k, r[k]))
         return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += r[k];
   media = suma / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - media) * (r[k] - media);
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- Ver la cabecera: todo se lee en 2, no en 1. Eso ES el shift(1).
   double media = 0.0, desv = 0.0, r_prev = 0.0;
   bool hay_z = MediaYDesv(2, InpVentana, media, desv) && desv > 0.0
                && Ratio(2, r_prev);

   double z = 0.0;
   if(hay_z)
      z = (r_prev - media) / desv;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(hay_z && z < -InpUmbralZEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(hay_z && z > InpUmbralZEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      bool debe_salir = (hay_z && MathAbs(z) < InpUmbralZSalida) || dentro >= InpHoldMax;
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
