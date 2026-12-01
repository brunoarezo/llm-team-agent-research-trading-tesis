//+------------------------------------------------------------------+
//| PAIR_gbpusd-audusd_1h_d27fd511.mq5                               |
//| Reversion del spread libra-dolar frente a aussie-dolar por       |
//| z-score, con filtro de amplitud minima de la desviacion.         |
//|                                                                  |
//| EL FILTRO `valido` APAGA LA BARRA ENTERA, NO SOLO LA ENTRADA     |
//|   `valido = desviacion > min_disp`. Si no se cumple, el fuente   |
//|   hace `continue` ANTES de la maquina de estados: en esa barra   |
//|   no se entra, pero TAMPOCO se sale, ni por reversion ni por     |
//|   plazo. Un port que solo filtrara la entrada saldria en barras  |
//|   que el motor no toca.                                          |
//|                                                                  |
//| UN z INVALIDO O UNA BARRA NO VALIDA *SI* AVANZA EL CONTADOR      |
//|   `if not valido or isnan(z): if posicion != 0: barras += 1;     |
//|   continue`. El plazo corre, pero la salida por plazo solo se    |
//|   comprueba en una barra valida.                                 |
//|                                                                  |
//| Con la ventana incompleta la desviacion es NaN y `NaN > min_disp`|
//| es False: la misma rama. Con desviacion cero, idem.              |
//|                                                                  |
//| Entradas ESTRICTAS (`<`, `>`), salida `abs(z) < exit_z`.         |
//| ddof=1 y SIN shift: la ventana incluye la barra que decide.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpLookback  = 119;                    // lookback
input double   InpEntryZ    = 2.1122737212412854;     // entry_z
input double   InpExitZ     = 0.1544093745354206;     // exit_z
input double   InpMinDisp   = 0.0022342064639037026;  // min_disp
input int      InpHoldMax   = 128;                    // hold_max
input string   InpSimboloB  = "AUDUSD_TESIS_1H";      // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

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
   //--- `valido` exige desviacion > min_disp; con eso el z ya es finito.
   bool valido = MediaYDesv(1, InpLookback, 1, media, desv)
                 && desv > InpMinDisp && Spread(1, s1);
   if(!valido)
     {
      //--- Barra apagada: el contador SI avanza, nada mas. Ver la cabecera.
      if(posicion != 0)
         dentro++;
      return;
     }
   double z = (s1 - media) / desv;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z < -InpEntryZ)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpEntryZ)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpExitZ || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   //--- Entrada y salida nunca coinciden: la entrada exige estar plano y la
   //--- salida estar dentro (medido en Python: 0 barras de 51.217).
   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
