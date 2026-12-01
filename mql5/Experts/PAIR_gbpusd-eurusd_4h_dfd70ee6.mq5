//+------------------------------------------------------------------+
//| PAIR_gbpusd-eurusd_4h_dfd70ee6.mq5                               |
//| Reversion del spread libra-dolar frente a euro-dolar en 4h con   |
//| banda de salida, corte por dislocacion que no revierte y plazo   |
//| maximo.                                                          |
//|                                                                  |
//| LAS SALIDAS SON UNILATERALES, NO SOBRE abs(z)                    |
//|   Estando largo el spread: `reverted = zi > -z_exit` y           |
//|   `blown = zi < -z_stop`. Es decir, el largo solo sigue vivo     |
//|   mientras -z_stop <= z <= -z_exit; cualquier z por encima de    |
//|   -0,1109 lo cierra, incluido un z muy positivo. Estando corto,  |
//|   simetrico: `zi < z_exit` o `zi > z_stop`. Portarlo como        |
//|   abs(z) < z_exit cerraria en otras barras.                      |
//|                                                                  |
//| SIN DESPLAZAMIENTO                                               |
//|   El z de la barra i decide en la barra i: en MQL5, el indice 1  |
//|   con la ventana de 107 terminando ahi. ddof=1, y desviacion     |
//|   cero se trata como z invalido.                                 |
//|                                                                  |
//| UNA BARRA INVALIDA NO CUENTA PLAZO                               |
//|   `if np.isnan(zi): continue` -- sin tocar `bars_in_pos`.        |
//|                                                                  |
//| ENTRADA Y SALIDA NUNCA CAEN EN LA MISMA BARRA                    |
//|   Es un if/elif sobre `position`. Medido en Python sobre las     |
//|   12.812 barras intersecadas: 258 entradas, 257 salidas, 0       |
//|   barras con las dos. No hace falta la guarda de conflicto.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana  = 107;                  // ventana
input double   InpZEntry   = 1.3550012766847073;   // z_entry
input double   InpZExit    = 0.11090390393510031;  // z_exit
input double   InpZStop    = 3.625399188888115;    // z_stop
input int      InpHoldMax  = 83;                   // hold_max
input string   InpSimboloB = "EURUSD_TESIS_4H";    // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: position / bars_in_pos.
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
      //--- Spread barato -> largo gbpusd / corto eurusd.
      if(z < -InpZEntry)
        { entrada_larga = true; posicion = 1;  dentro = 0; }
      //--- Spread caro -> corto gbpusd / largo eurusd.
      else if(z > InpZEntry)
        { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else if(posicion == 1)
     {
      dentro++;
      bool revertido = (z > -InpZExit);
      bool reventado = (z < -InpZStop);
      bool vencido   = (dentro >= InpHoldMax);
      if(revertido || reventado || vencido)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else
     {
      dentro++;
      bool revertido = (z < InpZExit);
      bool reventado = (z > InpZStop);
      bool vencido   = (dentro >= InpHoldMax);
      if(revertido || reventado || vencido)
        { salida = true; posicion = 0; dentro = 0; }
     }

   if(salida)         arnes.Cerrar();
   if(entrada_larga)  arnes.AbrirSpread(true);
   if(entrada_corta)  arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
