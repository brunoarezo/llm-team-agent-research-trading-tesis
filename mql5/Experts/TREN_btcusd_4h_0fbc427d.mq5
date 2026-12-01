//+------------------------------------------------------------------+
//| TREN_btcusd_4h_0fbc427d.mq5                                      |
//| Ruptura de canal de cierres en bitcoin con filtro de expansion   |
//| de volatilidad (ATR contra su propia mediana) y tendencia por    |
//| media simple.                                                     |
//|                                                                  |
//| LOS DOS CANALES Y LA SMA NO VAN DESPLAZADOS                     |
//|   `close.rolling(entry_len).max()` y `.min()` y la media de      |
//|   tendencia se evaluan SIN shift: incluyen el propio cierre de   |
//|   la barra que decide.                                           |
//|                                                                  |
//| LA MEDIANA ES SOBRE 200 VALORES DE ATR14, NO SOBRE PRECIOS       |
//|   `atr14.rolling(200).median()`: se reconstruye la serie de 200  |
//|   ATR(14) terminando en la barra que decide y se toma la mediana.|
//|                                                                  |
//| SIN MAQUINA DE ESTADOS: ENTRIES Y EXITS SON CRUDAS                |
//|   El fuente no lleva bucle con posicion; 0 conflictos y sin      |
//|   Calentar(): todo se recalcula con CopyXxx en cada tick.        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpEntryLen = 42;                  // entry_len
input int      InpExitLen  = 14;                  // exit_len
input double   InpAtrMult  = 0.8286233249235562;  // atr_mult
input int      InpTrendMa  = 38;                  // trend_ma
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_PERIODO 14
#define VENTANA_MED 200

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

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

bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

//--- ATR de media simple de `n` barras terminando en `desp`.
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

//--- Mediana de `cuantos` ATR(n_tr) terminando en la barra 1.
bool AtrMediana(const int n_tr, const int cuantos, double &salida)
  {
   int necesarios = cuantos + n_tr - 1;
   int total = necesarios + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, 1, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, 1, total, c) != total) return(false);

   double tr[];
   ArrayResize(tr, necesarios);
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      tr[k - 1] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }

   double atr[];
   ArrayResize(atr, cuantos);
   for(int m = 0; m < cuantos; m++)
     {
      double s = 0.0;
      for(int q = m; q < m + n_tr; q++) s += tr[q];
      atr[m] = s / n_tr;
     }

   ArraySort(atr);
   salida = (cuantos % 2 == 1) ? atr[cuantos / 2]
                                : 0.5 * (atr[cuantos / 2 - 1] + atr[cuantos / 2]);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double dh = 0.0, dl = 0.0, sma = 0.0, atr14 = 0.0, atrmed = 0.0;
   bool hay_dh  = MaxCierres(1, InpEntryLen, dh);
   bool hay_dl  = MinCierres(1, InpExitLen, dl);
   bool hay_sma = Media(1, InpTrendMa, sma);
   bool hay_atr = AtrSimple(1, ATR_PERIODO, atr14);
   bool hay_med = AtrMediana(ATR_PERIODO, VENTANA_MED, atrmed);

   bool breakout_up   = hay_dh && (c1 >= dh);
   bool vol_expansion = hay_atr && hay_med && (atr14 > InpAtrMult * atrmed);
   bool trend_ok       = hay_sma && (c1 > sma);
   bool entrada = breakout_up && vol_expansion && trend_ok;

   bool breakdown   = hay_dl && (c1 <= dl);
   bool below_trend = hay_sma && (c1 < sma);
   bool salida = breakdown || below_trend;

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
