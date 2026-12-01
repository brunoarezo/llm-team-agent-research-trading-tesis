//+------------------------------------------------------------------+
//| PAIR_eurusd-gbpusd_4h_b1520fff.mq5                               |
//| Reversion del spread euro-dolar frente a libra-dolar por z-score |
//| del log-cociente, con salida por cruce de la media.              |
//|                                                                  |
//| LAS SALIDAS SON ASIMETRICAS                                      |
//|   El largo sale con `z >= -z_salida` y el corto con              |
//|   `z <= z_salida`. NO es `abs(z) < z_salida`: un largo tambien   |
//|   sale si el z se dispara al alza, y al reves.                   |
//|                                                                  |
//| LAS ENTRADAS SON CON IGUALDAD                                    |
//|   `z <= -z_entrada` y `z >= z_entrada`, no estrictas. Da igual   |
//|   casi siempre; se replica tal cual.                             |
//|                                                                  |
//| UN z INVALIDO NO TOCA EL CONTADOR                                |
//|   `if np.isnan(z): continue` ANTES de incrementar. Con la        |
//|   desviacion a cero el z es inf o nan y el fuente lo vuelve nan: |
//|   `desv <= 0` es "barra saltada", sin contar plazo.              |
//|                                                                  |
//| El `reindex(...).ffill()` de la pata B no hace nada: el driver   |
//| ya entrega las dos series sobre el indice INTERSECADO.           |
//|                                                                  |
//| ddof=1 y SIN shift: la ventana incluye la barra que decide.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana   = 113;                 // ventana
input double   InpZEntrada  = 1.6976222632940423;  // z_entrada
input double   InpZSalida   = 0.18888359246206185; // z_salida
input int      InpHoldMax   = 38;                  // hold_max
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
   if(!MediaYDesv(1, InpVentana, 1, media, desv) || desv <= 0.0 || !Spread(1, s1))
      return;                                   // z NaN: la barra se salta
   double z = (s1 - media) / desv;

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z <= -InpZEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z >= InpZEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else if(posicion == 1)
     {
      dentro++;
      //--- Asimetrica a proposito. NO es abs(z) < z_salida.
      if(z >= -InpZSalida || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else
     {
      dentro++;
      if(z <= InpZSalida || dentro >= InpHoldMax)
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
