//+------------------------------------------------------------------+
//| TREN_sp500_2h_4b6457ed.mq5                                       |
//| Compra del retroceso contenido en tendencia del S&P 500: cierre   |
//| sobre la media larga, caida de pullback_min a pullback_max ATR   |
//| desde el maximo reciente, y vela de recuperacion (close>open).   |
//| Suelta por recuperar el maximo previo, perder la media o plazo.  |
//|                                                                  |
//| NO HAY "EN POSICION": LAS DOS SENALES SON CRUDAS                  |
//|   El fuente no lleva ningun `in_position`. `entries` y `exits`   |
//|   (23.757 salidas para 511 operaciones) se calculan sobre toda   |
//|   la serie y el motor abre/cierra segun arnes.Abierto(). Lo unico|
//|   con memoria es `last_entry_idx`: la distancia en barras desde  |
//|   la ULTIMA barra en que `entries` fue verdadera, se actualice o |
//|   no una posicion real.                                          |
//|                                                                  |
//| LA SALIDA POR TIEMPO CUENTA DESDE LA ULTIMA SENAL, NO DESDE EL    |
//| LLENADO                                                           |
//|   `bars_since_entry = i - last_entry_idx`; si `entries` vuelve a  |
//|   dispararse estando ya "dentro" (lo cual puede pasar, al no     |
//|   filtrar por estado), el contador se reinicia igual.             |
//|                                                                  |
//| EL ESTADO (last_entry_idx) ES EXACTO: SE CALIENTA DESDE LA        |
//| HISTORIA ANTERIOR AL ARRANQUE, ACOTADO A InpDesde.                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaTrend      = 50;                   // ma_trend
input int      InpLookbackHigh = 26;                    // lookback_high
input double   InpPullbackMin  = 1.663168105809458;     // pullback_min
input double   InpPullbackMax  = 3.983809057221167;     // pullback_max
input int      InpHoldMax      = 5;                     // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_PERIODO 14

CTesisArnes arnes;

bool     g_tuvo_entrada = false;
int      g_desde        = 0;
datetime g_ultima       = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool AtrSimple(const int desp, const int n, double &salida)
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

//--- Senal de entrada cruda de la barra `desp`.
bool Entrada(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   double o = iOpen(_Symbol, _Period, desp);
   if(c <= 0.0 || o <= 0.0) return(false);

   double trend_ma = 0.0;
   if(!Media(desp, InpMaTrend, trend_ma)) return(false);

   double atr = 0.0;
   if(!AtrSimple(desp, ATR_PERIODO, atr) || atr <= 0.0) return(false);

   double rolling_high = 0.0;
   if(!MaxCierres(desp, InpLookbackHigh, rolling_high)) return(false);

   double drawdown_atr = (rolling_high - c) / atr;

   bool uptrend     = (c > trend_ma);
   bool pullback_ok = (drawdown_atr >= InpPullbackMin) && (drawdown_atr <= InpPullbackMax);
   bool recovery    = (c > o);

   return(uptrend && pullback_ok && recovery);
  }

//--- Senal de salida cruda de la barra `desp` (exit_breakout, perdida
//--- de tendencia o tiempo desde la ultima entrada).
bool Salida(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   double trend_ma = 0.0;
   bool exit_trend_break = Media(desp, InpMaTrend, trend_ma) && (c < trend_ma);

   double rolling_high_prev = 0.0;
   bool exit_breakout = MaxCierres(desp + 1, InpLookbackHigh, rolling_high_prev)
                        && (c > rolling_high_prev);

   bool time_exit = g_tuvo_entrada && (g_desde >= InpHoldMax);

   return(exit_breakout || exit_trend_break || time_exit);
  }

//--- Actualiza `last_entry_idx` (como distancia en barras). Debe
//--- llamarse una vez por barra, de la mas vieja a la mas nueva.
void ActualizarDesde(const bool entrada_cruda)
  {
   if(entrada_cruda)
     {
      g_tuvo_entrada = true;
      g_desde = 0;
     }
   else if(g_tuvo_entrada)
      g_desde++;
  }

void Reconstruir(void)
  {
   g_tuvo_entrada = false;
   g_desde = 0;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
      ActualizarDesde(Entrada(d));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada = Entrada(1);
   //--- `g_desde` debe reflejar el estado ANTES de la barra 1 para la
   //--- salida (bars_since_entry se evalua con last_entry_idx ya
   //--- actualizado para la barra 1 en el fuente, ya que la entrada se
   //--- resuelve primero dentro del mismo paso del bucle).
   ActualizarDesde(entrada);
   bool salida = Salida(1);

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
