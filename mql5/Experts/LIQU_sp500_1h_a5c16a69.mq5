//+------------------------------------------------------------------+
//| LIQU_sp500_1h_a5c16a69.mq5                                       |
//| Absorcion del panico intradia en sp500: compra de la extension   |
//| bajista ya revertida dentro de la propia barra, con volumen por  |
//| encima de su mediana; suelta cuando el cierre supera su media    |
//| de ma_exit barras.                                                |
//|                                                                  |
//| ENTRADA Y SALIDA SON LAS DOS MASCARAS CRUDAS, SIN NINGUNA         |
//| MAQUINA DE ESTADOS                                                |
//|   El fuente no lleva ningun bucle con `in_position`: `entries` y |
//|   `exits` son condiciones vectorizadas puras, evaluadas en cada  |
//|   barra sin memoria. El motor (aqui el arnes) es el UNICO que    |
//|   decide si una senal se traduce en una operacion real. Por eso  |
//|   este port no necesita Calentar(): no hay estado propio que     |
//|   calentar, cada barra se recalcula desde cero con CopyXxx.      |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 16 VECES SEGUN EL .md        |
//|   `close > ma_exit_line` es verdadera en la gran mayoria de las  |
//|   barras (29.547 salidas crudas sobre 50.959), asi que se solapa |
//|   a menudo con la entrada. Guarda de conflicto de siempre.        |
//|                                                                  |
//| is_lowest USA <= (no <), con rolling_low INCLUYENDO LA BARRA      |
//| ACTUAL: casi siempre es verdadera cuando hay suficiente historia. |
//|                                                                  |
//| LA MEDIANA DE VOLUMEN ES SIEMPRE DE 100 BARRAS (no es un          |
//| parametro): `volume.rolling(100, min_periods=100).median()`.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

#define VENTANA_MEDIANA_VOL 100   // no es un parametro, viene fijo en el fuente

input int      InpLookback = 22;                   // lookback
input int      InpAtrLen   = 7;                    // atr_len
input double   InpExtMult  = 1.061385219590396;    // ext_mult
input double   InpRevFrac  = 0.899457846640774;    // rev_frac
input int      InpMaExit   = 60;                   // ma_exit
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimpleAt(const int desp, const int n, double &salida)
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

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Mediana de los VENTANA_MEDIANA_VOL volumenes de tics que
//--- terminan en `desp`.
bool MedianaVolumenAt(const int desp, double &salida)
  {
   int n = VENTANA_MEDIANA_VOL;
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double d[];
   ArrayResize(d, n);
   for(int k = 0; k < n; k++) d[k] = (double)v[k];
   ArraySort(d);
   salida = (n % 2 == 1) ? d[n / 2] : 0.5 * (d[n / 2 - 1] + d[n / 2]);
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol,  _Period, 1);
   if(c1 <= 0.0) return;

   double rolling_low[];
   bool hay_low = (CopyLow(_Symbol, _Period, 1, InpLookback, rolling_low) == InpLookback);
   bool is_lowest = false;
   if(hay_low)
     {
      double minimo = rolling_low[ArrayMinimum(rolling_low)];
      is_lowest = (l1 <= minimo);
     }

   double atr;
   bool hay_atr = AtrSimpleAt(1, InpAtrLen, atr);

   double c_lag = iClose(_Symbol, _Period, 1 + InpLookback);
   bool extension_ok = false;
   if(hay_atr && atr != 0.0 && c_lag > 0.0)
      extension_ok = (((c_lag - c1) / atr) > InpExtMult);

   double bar_range = h1 - l1;
   bool absorption_ok = false;
   if(bar_range > 0.0)
      absorption_ok = (((c1 - l1) / bar_range) > InpRevFrac);

   double vol_median;
   bool hay_vol_median = MedianaVolumenAt(1, vol_median);
   long  vol_actual = iTickVolume(_Symbol, _Period, 1);
   bool vol_active = hay_vol_median && ((double)vol_actual > vol_median);

   bool entrada = is_lowest && extension_ok && absorption_ok && vol_active;

   double ma_exit_line;
   bool hay_ma_exit = Media(1, InpMaExit, ma_exit_line);
   bool salida = hay_ma_exit && (c1 > ma_exit_line);

   //--- Conflicto: 16 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
