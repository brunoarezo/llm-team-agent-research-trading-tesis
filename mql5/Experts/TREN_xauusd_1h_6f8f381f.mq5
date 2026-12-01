//+------------------------------------------------------------------+
//| TREN_xauusd_1h_6f8f381f.mq5                                      |
//| Continuacion del impulso del oro: ruptura de N cierres con       |
//| expansion de volumen de tics y filtro de media larga; salida por |
//| canal opuesto de S barras o por perdida de la media.             |
//|                                                                  |
//| SIN MAQUINA DE ESTADOS: entradas y salidas son condiciones       |
//|   crudas e independientes (el fuente no filtra por posicion), 0  |
//|   conflictos. La guarda queda igual, por uniformidad.            |
//|                                                                  |
//| LOS CANALES USAN shift(1): el maximo/minimo de N/S cierres       |
//|   EXCLUYE la barra que decide, se lee desde la barra 2.          |
//|                                                                  |
//| LA MEDIANA DE VOLUMEN TAMBIEN VA DESPLAZADA, EL RATIO NO          |
//|   `median_vol_100 = volume.shift(1).rolling(100).median()`: la   |
//|   mediana de las 100 barras PREVIAS. `vol_ratio = volume /       |
//|   median_vol_100` usa el volumen de HOY sin desplazar. Volumen   |
//|   es de tics (`iTickVolume`), no el real.                        |
//|                                                                  |
//| LA MEDIA DE L BARRAS SI INCLUYE LA BARRA ACTUAL                   |
//|   `sma_L = close.rolling(L).mean()`, sin shift: se usa tanto     |
//|   para el filtro de entrada como para una de las dos salidas.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpN       = 18;                   // N
input int      InpS       = 18;                   // S
input int      InpL       = 53;                   // L
input double   InpV       = 2.4735247369061937;   // v
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- Minimo de `n` cierres terminando en `desp`.
bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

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

//--- Mediana de `n` volumenes de tics terminando en `desp`.
bool MedianaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   ArraySort(v);
   int m = n / 2;
   salida = (n % 2 == 1) ? (double)v[m] : 0.5 * ((double)v[m - 1] + (double)v[m]);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double prev_high = 0.0, prev_low = 0.0, sma = 0.0, mediana_vol = 0.0;
   bool hay_ph = MaxCierres(2, InpN, prev_high);
   bool hay_pl = MinCierres(2, InpS, prev_low);
   bool hay_sma = MediaCierres(1, InpL, sma);
   bool hay_mv = MedianaVolumen(2, 100, mediana_vol);

   double vol_actual = (double)iTickVolume(_Symbol, _Period, 1);

   bool vol_expansion = false;
   if(hay_mv)
     {
      if(mediana_vol > 0.0)
         vol_expansion = (vol_actual / mediana_vol) > InpV;
      else
         vol_expansion = (vol_actual > 0.0);   // x/0 = +inf > v, siempre que x > 0
     }

   bool breakout   = hay_ph && (c1 > prev_high);
   bool above_sma  = hay_sma && (c1 > sma);
   bool entrada    = breakout && vol_expansion && above_sma;

   bool exit_channel = hay_pl && (c1 < prev_low);
   bool exit_sma     = hay_sma && (c1 < sma);
   bool salida       = exit_channel || exit_sma;

   //--- Conflicto: 0 barras en el fuente. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
