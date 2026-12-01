//+------------------------------------------------------------------+
//| PAIR_eurusd-gbpusd_4h_f1e65125.mq5                               |
//| Reversion del spread euro-dolar frente a libra-dolar en 4h por   |
//| z-score del log-cociente con ventana larga.                      |
//|                                                                  |
//| UN z INVALIDO *SI* AVANZA EL CONTADOR, PERO NO SALE              |
//|   `if isnan(zi): if position != 0: bars += 1; continue`. El      |
//|   plazo corre en las barras sin z, pero la salida por plazo solo |
//|   se COMPRUEBA en una barra con z valido. Un port que saliera    |
//|   por plazo en la barra invalida adelantaria esas salidas.       |
//|                                                                  |
//| LAS SALIDAS SON ASIMETRICAS                                      |
//|   El largo sale con `z >= -z_exit` y el corto con `z <= z_exit`. |
//|   NO es `abs(z) < z_exit`.                                       |
//|                                                                  |
//| LAS ENTRADAS SON CON IGUALDAD: `z <= -z_entry`, `z >= z_entry`.  |
//|                                                                  |
//| ddof=1, `std.replace(0, nan)`: desviacion cero = z invalido.     |
//| SIN shift: la ventana incluye la barra que decide.               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpZWin      = 131;                 // z_win
input double   InpZEntry    = 1.7040299875662075;  // z_entry
input double   InpZExit     = 0.725204553729883;   // z_exit
input int      InpHoldMax   = 95;                  // hold_max
input string   InpSimboloB  = "GBPUSD_TESIS_4H";   // segunda pata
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

//--- Log-cociente de la barra `desp`. La pata B se lee por marca de tiempo.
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
   bool hay = MediaYDesv(1, InpZWin, 1, media, desv) && desv > 0.0 && Spread(1, s1);
   if(!hay)
     {
      //--- z invalido: el contador SI avanza, la salida NO se evalua.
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
   else if(posicion == 1)
     {
      dentro++;
      //--- Asimetrica a proposito. NO es abs(z) < z_exit.
      if(z >= -InpZExit || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else
     {
      dentro++;
      if(z <= InpZExit || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   //--- Entrada y salida nunca coinciden: la entrada exige estar plano y la
   //--- salida estar dentro (medido en Python: 0 barras de 12.812).
   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
