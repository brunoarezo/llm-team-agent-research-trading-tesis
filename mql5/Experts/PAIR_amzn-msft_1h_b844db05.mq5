//+------------------------------------------------------------------+
//| PAIR_amzn-msft_1h_b844db05.mq5                                   |
//| Reversion del spread amzn-msft por z-score del log-cociente,     |
//| con umbrales no estrictos y plazo que cuenta aun con z invalido. |
//|                                                                  |
//| LOS UMBRALES SON `<=` / `>=`, NO ESTRICTOS                        |
//|   Entrada: `zi <= -z_entry` / `zi >= z_entry`. Salida:           |
//|   `abs(zi) <= z_exit`. Al reves que la mayoria de los pares de   |
//|   esta tanda, que usan comparacion estricta.                      |
//|                                                                  |
//| UNA BARRA INVALIDA CUENTA PLAZO PERO NO SALE POR z                |
//|   `if isnan(zi): if position != 0: bars_in_pos += 1; continue`:  |
//|   el contador avanza pero la barra ni entra ni sale por cruce de |
//|   z (solo podria salir por hold_max, que SI se evalua porque el  |
//|   `continue` ya paso por el incremento).                          |
//|                                                                  |
//| `std` SE REEMPLAZA POR NaN SI ES CERO                             |
//|   `std.replace(0.0, np.nan)`: se replica exigiendo desv > 0.      |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                  |
//|                                                                  |
//| ddof=1.                                                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpZWindow  = 146;                  // z_window
input double   InpZEntry   = 2.0461574189381904;   // z_entry
input double   InpZExit    = 1.0560763097244747;   // z_exit
input int      InpHoldMax  = 183;                  // hold_max
input string   InpSimboloB = "MSFT_TESIS_1H";       // segunda pata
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
bool Spread(const int desp, double &salida)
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
   bool hay_z = MediaYDesv(1, InpZWindow, media, desv) && desv > 0.0 && Spread(1, s1);

   if(!hay_z)
     {
      //--- Ver la cabecera: el plazo avanza, pero no hay cruce de z que evaluar.
      if(posicion != 0)
         dentro++;
      return;
     }

   double z = (s1 - media) / desv;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z <= -InpZEntry)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z >= InpZEntry)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) <= InpZExit || dentro >= InpHoldMax)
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
