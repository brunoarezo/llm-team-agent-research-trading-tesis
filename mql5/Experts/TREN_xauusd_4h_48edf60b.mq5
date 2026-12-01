//+------------------------------------------------------------------+
//| TREN_xauusd_4h_48edf60b.mq5                                      |
//| Port de "Continuacion del oro tras retroceso sin expansion de    |
//| rango, filtrada por tendencia larga".                             |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, NO ES iATR                |
//|                                                                  |
//| `tr_slow` ES EL MISMO ATR                                         |
//|   El fuente calcula `atr = tr.rolling(atr_n).mean()` y despues   |
//|   `tr_slow = tr.rolling(atr_n).mean()`, con el MISMO atr_n. Son  |
//|   la misma serie con dos nombres. Se calcula una vez.             |
//|                                                                  |
//| LA VENTANA RAPIDA ES 5 FIJO, NO UN PARAMETRO                      |
//|   `tr.rolling(5)`. No esta en PARAM_SPACE y no se toca.           |
//|                                                                  |
//| EL RETARDO DE LA TENDENCIA SALE DE trend_n                        |
//|   `lag = max(int(trend_n / 4), 1)`. Con trend_n = 149 son 37     |
//|   barras. Derivado, no parametro: `trend_ma_lag` es LA MISMA     |
//|   media de 149 barras, 37 atras.                                  |
//|                                                                  |
//| EL RETROCESO SE MIDE EN ATR Y EXIGE SER POSITIVO                  |
//|   `(drawdown_atr > 0) & (drawdown_atr < d_max)`. El limite       |
//|   inferior importa: sin el, una barra que hace maximo nuevo      |
//|   —drawdown cero o negativo— entraria como si fuera un           |
//|   retroceso somero.                                               |
//|                                                                  |
//| LA SALIDA NO ESTA PROTEGIDA POR `valid`                           |
//|   `exits = (close < trend_ma & notna) | (drawdown > stop & notna)`|
//|   Cada rama lleva su propio `notna` y ninguna depende del `valid`|
//|   de la entrada. Asi que la salida puede disparar en barras en   |
//|   las que la entrada ni se evalua.                                |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHhN     = 26;                   // canal del maximo reciente (hh_n)
input int      InpAtrN    = 12;                   // ventana del ATR (atr_n)
input double   InpDMax    = 0.9531416530217871;   // retroceso maximo, en ATR (d_max)
input int      InpTrendN  = 149;                  // media de tendencia (trend_n)
input double   InpStopAtr = 2.011662273953136;    // stop, en ATR (stop_atr)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

// Fijos del fuente, no parametros.
#define TR_RAPIDO 5

CTesisArnes arnes;

// `lag = max(int(trend_n / 4), 1)`. Derivado.
int lag = 1;

int OnInit()
  {
   lag = MathMax((int)(InpTrendN / 4), 1);
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| True Range de `periodo` barras terminando en `desplaz`.          |
//+------------------------------------------------------------------+
bool TrSerie(const int desplaz, const int periodo, double &tr[])
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);

   ArrayResize(tr, periodo);
   for(int k = 1; k < n; k++)
     {
      double previo = c[k - 1];
      tr[k - 1] = MathMax(h[k] - l[k],
                          MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }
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

bool MaxAltos(const int desplaz, const int periodo, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desplaz, periodo, h) != periodo) return(false);
   salida = h[ArrayMaximum(h)];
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

   // --- ATR y contraccion de rango: una sola serie de TR ------------------
   double tr[];
   bool hay_tr = TrSerie(1, InpAtrN, tr);

   double atr = 0.0, tr_rapido = 0.0;
   bool hay_atr = false, hay_rapido = false;
   if(hay_tr)
     {
      double suma = 0.0;
      for(int i = 0; i < InpAtrN; i++) suma += tr[i];
      atr = suma / InpAtrN;
      hay_atr = (atr != 0.0);

      // `tr.rolling(5).mean()`: las 5 ultimas, que estan al final del array.
      if(InpAtrN >= TR_RAPIDO)
        {
         double s5 = 0.0;
         for(int i = InpAtrN - TR_RAPIDO; i < InpAtrN; i++) s5 += tr[i];
         tr_rapido = s5 / TR_RAPIDO;
         hay_rapido = true;
        }
     }
   // `tr_slow` es el MISMO atr: mismo atr_n.
   bool contraccion = hay_rapido && hay_atr && tr_rapido < atr;

   // --- maximo reciente y retroceso en ATR --------------------------------
   double hh;
   bool hay_hh = MaxAltos(1, InpHhN, hh);   // sin shift: INCLUYE la barra 1
   bool hay_dd = hay_hh && hay_atr;
   double drawdown_atr = hay_dd ? (hh - cierre) / atr : 0.0;

   // --- tendencia y su pendiente ------------------------------------------
   double trend_ma, trend_ma_lag;
   bool hay_ma  = MediaCierres(1, InpTrendN, trend_ma);
   bool hay_lag = MediaCierres(1 + lag, InpTrendN, trend_ma_lag);
   bool subiendo = hay_ma && hay_lag && trend_ma > trend_ma_lag;

   // --- entrada -----------------------------------------------------------
   bool valido = hay_atr && hay_hh && hay_ma && hay_lag;
   bool retroceso_somero = hay_dd && drawdown_atr > 0.0 && drawdown_atr < InpDMax;
   bool sobre_tendencia  = hay_ma && cierre > trend_ma;

   bool entrada = valido && retroceso_somero && sobre_tendencia
                  && subiendo && contraccion;

   // --- salida: cada rama con su propio notna, sin depender de `valid` ----
   bool rompe_tendencia = hay_ma && cierre < trend_ma;
   bool salta_stop      = hay_dd && drawdown_atr > InpStopAtr;
   bool salida = rompe_tendencia || salta_stop;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
