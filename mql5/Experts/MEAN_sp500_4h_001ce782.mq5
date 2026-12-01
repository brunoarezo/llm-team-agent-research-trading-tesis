//+------------------------------------------------------------------+
//| MEAN_sp500_4h_001ce782.mq5                                       |
//| Port de "Prima de reversion del retroceso profundo dentro de     |
//| tendencia alcista de largo plazo en sp500 4h".                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| ESTE RSI ES DE MEDIA SIMPLE, NO ewm NI WILDER                    |
//|   `gain.rolling(n, min_periods=n).mean()` sobre las n ultimas    |
//|   diferencias: n+1 cierres. `iRSI` (Wilder) y `RsiEwm` dan otra  |
//|   serie. Casos degenerados del fuente: perdida media 0 con       |
//|   ganancia > 0 da 100; las dos a 0 (precio plano) da 50.         |
//|                                                                  |
//| LA SALIDA POR RSI USA UN NIVEL FIJO DE 55                        |
//|   `_RSI_EXIT = 55.0` es constante del fuente, no parametro.      |
//|   Salida por `rsi > 55`, `close > sma_short` o hold_max.         |
//|                                                                  |
//| LA ENTRADA PIDE PRECIO POR DEBAJO DE LA MEDIA CORTA              |
//|   `close > sma_long & rsi < rsi_entry & close < sma_short`. La   |
//|   misma media corta que sirve de salida.                         |
//|                                                                  |
//| ENTRADAS Y SALIDAS FILTRADAS POR EL ESTADO                       |
//|   `if in_position: ... else: ...`. Medido: 524 entradas, 524     |
//|   salidas, 0 conflictos.                                         |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpMaLong   = 275;                 // media larga (ma_long)
input int      InpMaShort  = 13;                  // media corta (ma_short)
input int      InpRsiN     = 5;                   // periodo del RSI (rsi_n)
input double   InpRsiEntry = 36.99941430218407;   // RSI de entrada (rsi_entry)
input int      InpHoldMax  = 33;                  // tope de barras en posicion (hold_max)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

// Fijo del fuente.
#define RSI_EXIT 55.0

CTesisArnes arnes;

bool siguiendo     = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//+------------------------------------------------------------------+
//| RSI con media SIMPLE de `n` ganancias y perdidas.                |
//+------------------------------------------------------------------+
bool RsiSimple(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double g = 0.0, p = 0.0;
   for(int k = 1; k < total; k++)
     {
      double d = c[k] - c[k - 1];
      if(d > 0.0) g += d;
      if(d < 0.0) p += -d;
     }
   g /= n;
   p /= n;
   if(p == 0.0)
     {
      salida = (g > 0.0) ? 100.0 : 50.0;
      return(true);
     }
   double rs = g / p;
   salida = 100.0 - (100.0 / (1.0 + rs));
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

   double sma_long, sma_short, rsi;
   bool hay_long  = MediaCierres(1, InpMaLong, sma_long);
   bool hay_short = MediaCierres(1, InpMaShort, sma_short);
   bool hay_rsi   = RsiSimple(1, InpRsiN, rsi);

   bool entrada_cruda = hay_long && hay_short && hay_rsi
                        && (cierre > sma_long)
                        && (rsi < InpRsiEntry)
                        && (cierre < sma_short);

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      bool por_rsi    = hay_rsi && (rsi > RSI_EXIT);
      bool por_precio = hay_short && (cierre > sma_short);
      bool por_tiempo = barras_dentro >= InpHoldMax;
      if(por_rsi || por_precio || por_tiempo)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }
   else
     {
      if(entrada_cruda)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
        }
     }

   //--- Conflicto: 0 barras medidas (filtradas por el estado).
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
