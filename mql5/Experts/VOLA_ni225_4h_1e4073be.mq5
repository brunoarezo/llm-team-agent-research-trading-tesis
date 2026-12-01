//+------------------------------------------------------------------+
//| VOLA_ni225_4h_1e4073be.mq5                                       |
//| Port de "Prima de volatilidad en el Nikkei: compra tras          |
//| contraccion extrema del rango realizado".                         |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL RANGO PERCENTIL ES ESTRICTAMENTE MENOR, Y SE DIVIDE ENTRE 60  |
//|   `rolling(lookback).apply(lambda x: (x < x[-1]).mean())`.       |
//|   Dos detalles que cambian el numero:                             |
//|     · la comparacion es `<`, no `<=`: la propia observacion NO   |
//|       se cuenta a si misma;                                       |
//|     · el divisor es el tamaño de la ventana (60), no 59.         |
//|   Con `<=` el rango sube 1/60 y, con un umbral de 0,3295, eso    |
//|   mueve entradas.                                                 |
//|                                                                  |
//| LA MEDIANA DE VENTANA PAR ES EL PROMEDIO DE LOS DOS CENTRALES    |
//|   lookback = 60 es par, asi que `rolling.median()` promedia los  |
//|   elementos 29 y 30 de la muestra ordenada. Tomar uno solo da    |
//|   otra serie.                                                     |
//|                                                                  |
//| MISMA COLA DE PENDIENTES QUE LOS OTROS DOS PORTS VOLA            |
//|   Las salidas se calculan por cada entrada CRUDA, y aqui hay     |
//|   3.358 de ellas. Medido: hasta 21 vivas a la vez, que es        |
//|   exactamente hold_bars. Con un solo estado se perderian las     |
//|   salidas de las solapadas.                                       |
//|                                                                  |
//|   La condicion de salida temprana, `vol_normalized`, NO depende  |
//|   de la entrada: es la misma para todas las pendientes en una    |
//|   barra dada. Se evalua una vez.                                  |
//|                                                                  |
//| EL RANGO REALIZADO ES ATR DIVIDIDO POR EL CIERRE                  |
//|   `realized_range = atr / close`. Es relativo, no absoluto: sin  |
//|   dividir, el Nikkei de 2018 y el de 2026 no serian comparables. |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpAtrN     = 20;                    // ventana del ATR (atr_n)
input int      InpLookback = 60;                    // ventana del rango percentil (lookback)
input double   InpPctLow   = 0.32950085319943556;   // percentil que marca contraccion (pct_low)
input int      InpTrendN   = 22;                    // media de tendencia (trend_n)
input int      InpHoldBars = 21;                    // plazo de la salida (hold_bars)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define MAX_PENDIENTES 64

CTesisArnes arnes;

int  pend_restantes[MAX_PENDIENTES];
bool pend_viva[MAX_PENDIENTES];

int OnInit()
  {
   for(int i = 0; i < MAX_PENDIENTES; i++) pend_viva[i] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Calcula el rango realizado de las ultimas `lookback` barras, su  |
//| rango percentil y su mediana. Devuelve false si falta historia.  |
//+------------------------------------------------------------------+
bool RangoRealizado(double &rr_actual, double &rank, double &mediana)
  {
   // Barras necesarias: la ventana del percentil, mas la del ATR, mas una
   // para el True Range de la mas vieja.
   int M = InpLookback + InpAtrN + 1;

   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, M, h) != M) return(false);
   if(CopyLow(_Symbol,   _Period, 1, M, l) != M) return(false);
   if(CopyClose(_Symbol, _Period, 1, M, c) != M) return(false);
   // c[M-1] es la barra 1; c[0] la mas vieja.

   double tr[];
   ArrayResize(tr, M);
   tr[0] = 0.0;
   for(int k = 1; k < M; k++)
     {
      double previo = c[k - 1];
      tr[k] = MathMax(h[k] - l[k],
                      MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }

   // rango realizado = atr / close, valido desde k = atr_n.
   double rr[];
   ArrayResize(rr, M);
   for(int k = 0; k < M; k++) rr[k] = 0.0;
   for(int k = InpAtrN; k < M; k++)
     {
      double suma = 0.0;
      for(int j = k - InpAtrN + 1; j <= k; j++) suma += tr[j];
      if(c[k] == 0.0) return(false);
      rr[k] = (suma / InpAtrN) / c[k];
     }

   // Ventana del percentil: las ultimas `lookback` observaciones.
   int desde = M - InpLookback;          // = atr_n + 1, todas validas
   rr_actual = rr[M - 1];

   double muestra[];
   ArrayResize(muestra, InpLookback);
   int menores = 0;
   for(int k = desde; k < M; k++)
     {
      muestra[k - desde] = rr[k];
      if(rr[k] < rr_actual) menores++;   // ESTRICTAMENTE menor
     }
   rank = (double)menores / InpLookback; // divisor = tamaño de la ventana

   ArraySort(muestra);
   int m = InpLookback / 2;
   mediana = (InpLookback % 2 == 0)
             ? (muestra[m - 1] + muestra[m]) / 2.0    // ventana par: promedio
             : muestra[m];
   return(true);
  }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double rr_actual, rank, mediana;
   bool hay_rango = RangoRealizado(rr_actual, rank, mediana);

   // `vol_normalized`: el rango vuelve a su normal. No depende de la entrada,
   // asi que vale para todas las pendientes de esta barra.
   bool vol_normalizada = hay_rango && rr_actual >= mediana;

   // --- 1) resolver la cola ANTES de mirar la entrada ---------------------
   bool salida = false;
   for(int i = 0; i < MAX_PENDIENTES; i++)
     {
      if(!pend_viva[i]) continue;
      pend_restantes[i]--;

      if(vol_normalizada || pend_restantes[i] <= 0)
        {
         salida = true;
         pend_viva[i] = false;
        }
     }

   // --- 2) entrada cruda ---------------------------------------------------
   double trend_ma;
   bool hay_ma = MediaCierres(1, InpTrendN, trend_ma);

   bool entrada = hay_rango && hay_ma
                  && rank <= InpPctLow
                  && cierre > trend_ma;

   if(entrada)
      for(int i = 0; i < MAX_PENDIENTES; i++)
         if(!pend_viva[i])
           {
            pend_viva[i]      = true;
            pend_restantes[i] = InpHoldBars;
            break;
           }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
