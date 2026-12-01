//+------------------------------------------------------------------+
//| TREN_xauusd_4h_e7c13816.mq5                                      |
//| Continuacion de tendencia por cruce de EMAs en el oro, con       |
//| filtro de volatilidad contraida (percentil de ATR relativo) y   |
//| disparo de ruptura de canal.                                     |
//|                                                                  |
//| EL "RECIENTE" DE 4 BARRAS ES UNA IDENTIDAD BOOLEANA QUE NO HACE   |
//| NADA                                                              |
//|   El fuente construye `cross_recent` con un bucle de shifts       |
//|   1..3, pero la expresion es `A | (A & X)`, que algebraicamente  |
//|   es siempre igual a `A` (si A es falso, el termino tambien lo   |
//|   es; si A es verdadero, el OR ya es verdadero). `cross_recent`  |
//|   equivale exactamente a `trend_up_prev`: no es una trampa de     |
//|   pandas, es una identidad logica, verificable con cualquier      |
//|   tabla de verdad.                                                |
//|                                                                  |
//| LAS EMAs SON ewm(adjust=False), RECURSIVAS DESDE LA PRIMERA       |
//| BARRA DE LA SERIE (no la de TesisIndicadores.mqh, que es          |
//|   adjust=True). alpha = 2/(periodo+1). Se necesitan DOS puntos    |
//|   de la misma recursion -- terminando en la barra 1 (hoy, para el |
//|   filtro de salida) y en la barra 2 (ayer, para entrada) -- y se  |
//|   obtienen en un solo recorrido guardando el valor previo al      |
//|   ultimo paso.                                                    |
//|                                                                  |
//| TODO EL BLOQUE DE ENTRADA USA DATOS DE AYER (shift 1), LA SALIDA  |
//| POR TENDENCIA USA LOS DE HOY                                      |
//|   `trend_up_prev`, `compression_prev` y `breakout_prev` leen la   |
//|   barra 2 (y el canal de ruptura, la barra 3). `trend_down_now`   |
//|   y `channel_stop` leen la barra 1 (channel_low de la barra 2).   |
//|                                                                  |
//| EL PERCENTIL ES DE VENTANA CRECIENTE HASTA 200 (min_periods=50)   |
//|   Antes de completar 200 valores de atr_rel se usa el historial   |
//|   disponible, siempre que haya al menos 50. Se aproxima exigiendo |
//|   una ventana COMPLETA (sin NaN intercalados): solo puede diferir |
//|   de pandas en los primeros ~200 barras de TODA la serie, muy     |
//|   antes de que exista suficiente historial para la EMA lenta de   |
//|   96 barras y el canal de ruptura.                                |
//|                                                                  |
//| CONFLICTOS ENTRADA/SALIDA EN LA MISMA BARRA: 5 de 12.808. Son      |
//| condiciones crudas e independientes -- la guarda es la unica      |
//| defensa.                                                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpFastPeriod     = 28;                   // fast_period
input int      InpSlowPeriod     = 96;                   // slow_period
input int      InpAtrPeriod      = 23;                   // atr_period
input double   InpCompressionPct = 40.81580242741053;    // compression_pct
input int      InpChannelPeriod  = 6;                     // channel_period
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define VENTANA_PCT_MAX 200
#define VENTANA_PCT_MIN 50

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- EMA ewm(alpha, adjust=False) reconstruida desde la primera barra de
//--- toda la serie. Devuelve el valor terminando en la barra 1 (hoy) y el
//--- valor terminando en la barra 2 (ayer), en un solo recorrido.
bool EmaDosPuntos(const double alpha, double &en_bar1, double &en_bar2)
  {
   int total = Bars(_Symbol, _Period) - 1;   // barras 1..total, sin la 0
   if(total < 2) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, 1, total, c) != total) return(false);

   double y = c[0];           // y0 = x0, la primera barra de la serie
   double y_prev = y;
   for(int k = 1; k < total; k++)
     {
      if(k == total - 1)
         y_prev = y;           // valor justo antes del ultimo paso = barra 2
      y = alpha * c[k] + (1.0 - alpha) * y;
     }
   en_bar1 = y;
   en_bar2 = y_prev;
   return(true);
  }

//--- True Range de la barra `desp`.
bool RangoVerdadero(const int desp, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   double p = iClose(_Symbol, _Period, desp + 1);
   if(h <= 0.0 || p <= 0.0) return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
   return(true);
  }

//--- ATR de media SIMPLE de `n` barras terminando en `desp` (sin desplazar).
bool AtrSimpleAqui(const int desp, const int n, double &salida)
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

//--- atr_rel = atr/close, terminando en `desp`.
bool AtrRel(const int desp, double &salida)
  {
   double atr = 0.0;
   if(!AtrSimpleAqui(desp, InpAtrPeriod, atr)) return(false);
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);
   salida = atr / c;
   return(true);
  }

//--- Percentil (0..100, cuenta estrictamente menores) de atr_rel en `desp`
//--- dentro de una ventana creciente hasta VENTANA_PCT_MAX, exigiendo al
//--- menos VENTANA_PCT_MIN valores validos y consecutivos.
bool PercentilAtrRel(const int desp, double &salida)
  {
   double actual;
   if(!AtrRel(desp, actual)) return(false);

   int disponibles = (Bars(_Symbol, _Period) - 1) - InpAtrPeriod - desp + 1;
   if(disponibles < VENTANA_PCT_MIN) return(false);
   int ventana = MathMin(VENTANA_PCT_MAX, disponibles);

   int menores = 0;
   for(int k = 0; k < ventana; k++)
     {
      double v;
      if(!AtrRel(desp + k, v)) return(false);
      if(v < actual) menores++;
     }
   salida = (double)menores / ventana * 100.0;
   return(true);
  }

//--- Maximo de `n` altos terminando en `desp`.
bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- Minimo de `n` bajos terminando en `desp`.
bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0 || c2 <= 0.0)
      return;

   double alpha_fast = 2.0 / (InpFastPeriod + 1.0);
   double alpha_slow = 2.0 / (InpSlowPeriod + 1.0);

   double ema_fast_1 = 0.0, ema_fast_2 = 0.0, ema_slow_1 = 0.0, ema_slow_2 = 0.0;
   bool hay_ef = EmaDosPuntos(alpha_fast, ema_fast_1, ema_fast_2);
   bool hay_es = EmaDosPuntos(alpha_slow, ema_slow_1, ema_slow_2);

   double pct_bar2 = 0.0, prior_high_bar3 = 0.0, channel_low_bar2 = 0.0;
   bool hay_pct   = PercentilAtrRel(2, pct_bar2);
   bool hay_phigh = MaxAltos(3, InpChannelPeriod, prior_high_bar3);
   bool hay_clow  = MinBajos(2, InpChannelPeriod, channel_low_bar2);

   //--- trend_up_prev = cross_recent (identidad booleana, ver cabecera).
   bool trend_up_prev  = hay_ef && hay_es && (ema_fast_2 > ema_slow_2);
   bool compression_prev = hay_pct && (pct_bar2 < InpCompressionPct);
   bool breakout_prev    = hay_phigh && (c2 > prior_high_bar3);

   bool entrada = trend_up_prev && compression_prev && breakout_prev;

   bool trend_down_now = hay_ef && hay_es && (ema_fast_1 < ema_slow_1);
   bool channel_stop    = hay_clow && (c1 < channel_low_bar2);

   bool salida = trend_down_now || channel_stop;

   //--- Conflicto: 5 de 12.808 barras. Condiciones crudas, guarda obligatoria.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
