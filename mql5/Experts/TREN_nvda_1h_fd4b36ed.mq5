//+------------------------------------------------------------------+
//| TREN_nvda_1h_fd4b36ed.mq5                                        |
//| Compra del retroceso contenido en tendencia establecida de nvda: |
//| cierre sobre su media, por debajo del cierre de pullback_bars    |
//| barras atras pero sin perforar pullback_bars*atr_mult de ATR;    |
//| suelta por objetivo, plazo o perdida de la media.                 |
//|                                                                  |
//| EL ATR ES ewm(alpha=1/14, adjust=False, min_periods=14)          |
//|   Recursion de Wilder sembrada con el primer true range de TODA  |
//|   la serie, no la media simple de otros ports ni el EwmMedia con |
//|   adjust=True del include.                                        |
//|                                                                  |
//| LA PROFUNDIDAD DEL RETROCESO NO VA DESPLAZADA                     |
//|   `low.rolling(pullback_bars).min()` incluye la barra que        |
//|   decide; `close.shift(pullback_bars)` es el cierre, no el       |
//|   minimo, de hace esas barras.                                   |
//|                                                                  |
//| ENTRIES ES CRUDA (42 CONFLICTOS SOBRE 622 OPERACIONES)           |
//|   `entries` se devuelve sin filtrar por posicion. La salida sale |
//|   de un bucle con `in_position`, `target_price` (congelado en la |
//|   entrada) y `bars_held`, SEPARADO de arnes.Abierto(). En la     |
//|   misma barra en que sale, el fuente no vuelve a entrar (if/else |
//|   del bucle), y entrada+salida crudas a la vez es el conflicto   |
//|   que el motor ignora.                                            |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   Reconstruir() repasa, acotado a InpDesde, la recursion del ATR |
//|   y la maquina de posicion, de la barra mas vieja a la mas       |
//|   nueva.                                                          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSmaLen       = 27;                   // sma_len
input int      InpPullbackBars = 2;                    // pullback_bars
input double   InpAtrMult      = 1.2881917399798142;   // atr_mult
input double   InpExitAtr      = 3.234780780258253;    // exit_atr
input int      InpHoldMax      = 17;                   // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_PERIODO 14

CTesisArnes arnes;

//--- Estado de la recursion del ATR (ewm adjust=False, alpha=1/14).
bool   g_atr_iniciado = false;
double g_atr          = 0.0;
int    g_atr_vistos   = 0;

//--- Estado de la maquina de salida, separada de arnes.Abierto().
bool     g_dentro       = false;
int      g_barras       = 0;
double   g_target       = 0.0;
bool     g_target_valido = false;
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

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//--- Consume el true range de la barra `desp` en la recursion del ATR.
//--- Debe llamarse una vez por barra, de la mas vieja a la mas nueva.
void ActualizarAtr(const int desp)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   double c_prev = iClose(_Symbol, _Period, desp + 1);
   if(h <= 0.0 || l <= 0.0)
      return;

   double tr = (c_prev > 0.0)
               ? MathMax(h - l, MathMax(MathAbs(h - c_prev), MathAbs(l - c_prev)))
               : (h - l);

   double alpha = 1.0 / ATR_PERIODO;
   if(!g_atr_iniciado)
     {
      g_atr = tr;
      g_atr_iniciado = true;
     }
   else
      g_atr = alpha * tr + (1.0 - alpha) * g_atr;
   g_atr_vistos++;
  }

bool AtrActual(double &salida)
  {
   if(g_atr_vistos < ATR_PERIODO)
      return(false);
   salida = g_atr;
   return(true);
  }

//--- Senal de entrada cruda de la barra `desp`, usando el ATR ya
//--- actualizado para esa misma barra.
bool EntradaCruda(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   double c_shift = iClose(_Symbol, _Period, desp + InpPullbackBars);
   if(c <= 0.0 || c_shift <= 0.0) return(false);

   double sma = 0.0;
   if(!Media(desp, InpSmaLen, sma)) return(false);
   bool uptrend = (c > sma);

   bool pullback_condition = (c < c_shift);

   double low_min = 0.0;
   if(!MinBajos(desp, InpPullbackBars, low_min)) return(false);
   double pullback_depth = c - low_min;

   double atr = 0.0;
   if(!AtrActual(atr)) return(false);
   bool contained = (pullback_depth <= InpAtrMult * atr);

   return(uptrend && pullback_condition && contained);
  }

//--- Un paso de la maquina de salida (if/elif: nunca reentra en la
//--- misma barra en que sale). Devuelve verdadero si sale.
bool Paso(const int desp, const bool entrada_cruda)
  {
   if(g_dentro)
     {
      g_barras++;
      double c = iClose(_Symbol, _Period, desp);
      double sma = 0.0;
      bool structure_broken = Media(desp, InpSmaLen, sma) && (c < sma);
      bool tp_hit = g_target_valido && (c > g_target);
      bool time_hit = (g_barras >= InpHoldMax);

      if(tp_hit || time_hit || structure_broken)
        {
         g_dentro        = false;
         g_target_valido = false;
         return(true);
        }
      return(false);
     }

   if(entrada_cruda)
     {
      g_dentro = true;
      g_barras = 0;
      double atr = 0.0;
      if(AtrActual(atr))
        {
         g_target        = iClose(_Symbol, _Period, desp) + InpExitAtr * atr;
         g_target_valido = true;
        }
      else
         g_target_valido = false;
     }
   return(false);
  }

void Reconstruir(void)
  {
   g_atr_iniciado  = false;
   g_atr           = 0.0;
   g_atr_vistos    = 0;
   g_dentro        = false;
   g_barras        = 0;
   g_target_valido = false;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      ActualizarAtr(d);
      bool e = EntradaCruda(d);
      Paso(d, e);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   ActualizarAtr(1);
   bool entrada = EntradaCruda(1);   // cruda: se emite aunque haya posicion
   bool salida  = Paso(1, entrada);

   //--- Conflicto: 42 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
