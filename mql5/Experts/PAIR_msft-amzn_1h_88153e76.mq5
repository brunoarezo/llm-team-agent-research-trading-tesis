//+------------------------------------------------------------------+
//| PAIR_msft-amzn_1h_88153e76.mq5                                   |
//| Reversion del spread msft-amzn por z-score, con salida           |
//| ASIMETRICA: cada lado sale por su propio nivel, no por |z|.      |
//|                                                                  |
//| LA SALIDA NO ES abs(z) < k_out                                    |
//|   Largo sale con `z >= -k_out` (vuelve a subir por encima de      |
//|   -k_out) y corto sale con `z <= k_out` (vuelve a bajar por       |
//|   debajo de k_out). Con k_out positivo son dos gatillos           |
//|   distintos, no la version simetrica que usan otros pares de     |
//|   esta misma tanda.                                               |
//|                                                                  |
//| UNA BARRA INVALIDA CUENTA PLAZO PERO NO EVALUA SALIDA              |
//|   `if isnan(z): if state != 0: bars_in_position += 1; continue`. |
//|                                                                  |
//| `std` SE REEMPLAZA POR NaN SI ES CERO (`std.replace(0, np.nan)`). |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                  |
//|                                                                  |
//| ddof=1, umbrales de entrada estrictos.                            |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpNZ       = 150;                  // n_z
input double   InpKIn      = 1.9881223877396472;   // k_in
input double   InpKOut     = 0.6854730740654051;   // k_out
input int      InpHoldMax  = 64;                   // hold_max
input string   InpSimboloB = "AMZN_TESIS_1H";       // segunda pata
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

//--- Log-cociente de la barra `desp`. La pata B se lee por marca de tiempo.
bool Ratio(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca / cb);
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

   double media = 0.0, desv = 0.0, r1 = 0.0;
   bool hay_z = MediaYDesv(1, InpNZ, media, desv) && desv > 0.0 && Ratio(1, r1);

   if(!hay_z)
     {
      if(posicion != 0)
         dentro++;
      return;
     }

   double z = (r1 - media) / desv;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z < -InpKIn)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpKIn)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else if(posicion == 1)
     {
      dentro++;
      if(z >= -InpKOut || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else // posicion == -1
     {
      dentro++;
      if(z <= InpKOut || dentro >= InpHoldMax)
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
