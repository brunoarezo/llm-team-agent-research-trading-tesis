//+------------------------------------------------------------------+
//| VOLA_sp500_2h_a9c5fecd.mq5                                       |
//| Venta de prima de volatilidad: compra tras una barra de rango    |
//| expandido y cuerpo bajista cuyo cierre recupera la parte alta.   |
//|                                                                  |
//| LA SALIDA SE PROGRAMA DESDE CADA SENAL CRUDA, NO DESDE LA        |
//| POSICION ABIERTA                                                 |
//|   El fuente recorre TODAS las barras de senal -810 crudas- y     |
//|   para cada una busca la primera barra posterior, dentro de las  |
//|   15 siguientes, cuyo cierre supere el MAXIMO de la barra de     |
//|   senal; si no la hay, marca salida en la barra 15. Las salidas  |
//|   de senales que el motor nunca llego a tomar quedan igual en la |
//|   serie: 810 senales producen 765 barras de salida distintas.    |
//|                                                                  |
//|   Portarlo con una maquina de estados daria otra serie. Aqui se  |
//|   hace al reves y sin estado: la barra 1 es salida si alguna de  |
//|   las 15 barras anteriores es senal cruda y su salida programada |
//|   cae justo en la barra 1. Comprobado en Python: 765 salidas y   |
//|   805 entradas, identicas a las del motor.                       |
//|                                                                  |
//| LA ENTRADA SE ANULA SI ESA BARRA YA ES SALIDA                    |
//|   `entries = entries & ~exits` recorta 5 de las 810 crudas. Por  |
//|   eso no hay ninguna barra con entrada y salida a la vez: el     |
//|   conflicto esta resuelto en el propio fuente, no en el motor.   |
//|                                                                  |
//| EL RANGO SE MIDE CONTRA EL ATR DE LA BARRA ANTERIOR              |
//|   `atr.shift(1)`: media SIMPLE de 24 True Range que termina en   |
//|   la barra 2, no en la 1. Y `close_pos` usa                      |
//|   `bar_range.replace(0, nan)`: una barra sin rango no es senal.  |
//|                                                                  |
//| El tope `min(i + hold_bars, n - 1)` del fuente recorta la salida |
//| al ultimo dato del historico. En MT5 no hay "ultimo dato" en     |
//| tiempo de ejecucion, y da igual: una salida en la ultima barra   |
//| no tiene barra siguiente donde ejecutarse.                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN      = 24;                  // atr_n
input double   InpMultAtr   = 1.2192972779019153;  // mult_atr
input double   InpPosCierre = 0.41194298124618056; // pos_cierre
input int      InpHoldBars  = 15;                  // hold_bars
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE de `n` True Range terminando en la barra `desp`.
bool AtrMedio(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

//--- Senal cruda de la barra `desp`, antes del recorte por salida.
bool SenalCruda(const int desp)
  {
   double h = iHigh(_Symbol,  _Period, desp);
   double l = iLow(_Symbol,   _Period, desp);
   double c = iClose(_Symbol, _Period, desp);
   double o = iOpen(_Symbol,  _Period, desp);
   if(c <= 0.0 || o <= 0.0)
      return(false);

   if(c >= o)                            // condicion_bajista
      return(false);

   double rango = h - l;
   if(rango <= 0.0)                      // replace(0, nan): sin close_pos
      return(false);
   if((c - l) / rango <= InpPosCierre)   // condicion_recuperacion
      return(false);

   //--- atr.shift(1): el ATR termina en la barra anterior.
   double atr_prev = 0.0;
   if(!AtrMedio(desp + 1, InpAtrN, atr_prev))
      return(false);
   //--- atr_prev == 0 daria rango/0 = inf, que en pandas si supera el
   //--- umbral. No pasa nunca en el sp500, pero se replica igual.
   if(atr_prev > 0.0)
      return(rango / atr_prev > InpMultAtr);
   return(true);
  }

//--- Verdadero si la salida programada por alguna senal de las
//--- InpHoldBars barras anteriores cae exactamente en la barra 1.
bool EsSalida(void)
  {
   for(int k = 1; k <= InpHoldBars; k++)
     {
      int di = 1 + k;                    // desplazamiento de la barra de senal
      if(!SenalCruda(di))
         continue;

      double tope = iHigh(_Symbol, _Period, di);
      int    primera = 0;                // desplazamiento de la salida, 0 = ninguna
      int    limite  = di - InpHoldBars; // salida por tiempo (puede ser futura)

      for(int m = di - 1; m >= 1 && m >= limite; m--)
         if(iClose(_Symbol, _Period, m) > tope)
           { primera = m; break; }

      if(primera == 0)
        {
         if(limite < 1)                  // la salida por tiempo aun no llego
            continue;
         primera = limite;
        }
      if(primera == 1)
         return(true);
     }
   return(false);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool salida  = EsSalida();
   bool entrada = SenalCruda(1) && !salida;   // entries & ~exits

   //--- Conflicto: 0 barras. El fuente ya lo resuelve con `& ~exits`;
   //--- la guarda queda porque el criterio es el motor, no el argumento.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
