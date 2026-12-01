//+------------------------------------------------------------------+
//| VOLA_xauusd_1h_b75a8b16.mq5                                      |
//| Ruptura de compresion de volatilidad en el oro confirmada por    |
//| volumen de tics; sale por trailing proporcional al ancho de la   |
//| compresion o al perder la media.                                 |
//|                                                                  |
//| LA COMPRESION SE MIDE EN LA BARRA ANTERIOR, LA RUPTURA EN ESTA   |
//|   `(range_width < comp_threshold).shift(1)`: el ancho de i-1     |
//|   contra el cuantil de los 232 anchos que TERMINAN en i-1. La    |
//|   ruptura es `close[i] > max(high[i-23..i-1])` y el volumen de i |
//|   contra la media de 50 que termina en i-1. El 50 esta fijo en   |
//|   el fuente; no es parametro.                                    |
//|                                                                  |
//| EL ANCHO INCLUYE SU PROPIA BARRA Y SE DIVIDE POR SU CIERRE       |
//|   `(rolling(23).max(high) - rolling(23).min(low)) / close`, sin  |
//|   shift. El cuantil es el de pandas: interpolacion lineal sobre  |
//|   los 232 anchos ordenados.                                      |
//|                                                                  |
//| EL TRAILING ES MULTIPLICATIVO Y SU ANCHO ES EL DE i-1            |
//|   `running_max * (1 - 1.5 * ancho_en_entrada)`, con el ancho de  |
//|   la barra ANTERIOR a la ruptura y el maximo de cierres (no de   |
//|   maximos) desde la entrada, incluida la barra actual antes de   |
//|   comparar. El 1.5 esta fijo en el fuente.                       |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0. La maquina es    |
//| if/else: la barra que sale no reentra.                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNRange   = 23;                  // n_range
input double   InpCompPct  = 0.19639771285684482; // comp_pct
input int      InpPctWindow = 232;                // pct_window
input double   InpVolMult  = 1.0038341571397131;  // vol_mult
input int      InpExitMa   = 22;                  // exit_ma
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define TRAIL_MULT 1.5   // _TRAIL_MULT, fijo en el fuente
#define VOL_MA_N   50    // ventana fija de la media de volumen

CTesisArnes arnes;

bool   dentro        = false;
double max_corrida   = 0.0;
double ancho_entrada = 0.0;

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

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- Maximo de `n` maximos terminando en `desp`.
bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- Ancho del rango de InpNRange barras dividido por el cierre, para
//--- `cuantos` barras terminando en `desp`. salida[cuantos-1] es `desp`.
bool AnchoRango(const int desp, const int cuantos, double &salida[])
  {
   int total = cuantos + InpNRange - 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   ArrayResize(salida, cuantos);
   for(int k = 0; k < cuantos; k++)
     {
      double hi = h[k], lo = l[k];
      for(int j = 1; j < InpNRange; j++)
        {
         if(h[k + j] > hi) hi = h[k + j];
         if(l[k + j] < lo) lo = l[k + j];
        }
      double cierre = c[k + InpNRange - 1];
      if(cierre <= 0.0) return(false);
      salida[k] = (hi - lo) / cierre;
     }
   return(true);
  }

//--- Cuantil con la interpolacion lineal de pandas.
double CuantilDe(const double &buf[], const int n, const double q)
  {
   double v[];
   ArrayResize(v, n);
   ArrayCopy(v, buf, 0, 0, n);
   ArraySort(v);
   double pos = q * (n - 1);
   int lo = (int)MathFloor(pos);
   int hi = (int)MathCeil(pos);
   if(hi >= n) hi = n - 1;
   return(v[lo] + (v[hi] - v[lo]) * (pos - lo));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   //--- Compresion en la barra 2: su ancho contra el cuantil de los
   //--- InpPctWindow anchos que TERMINAN en la 2.
   double anchos[];
   bool hay_anchos = AnchoRango(2, InpPctWindow, anchos);
   double ancho2 = 0.0;
   bool comprimida = false;
   if(hay_anchos)
     {
      ancho2 = anchos[InpPctWindow - 1];
      double umbral = CuantilDe(anchos, InpPctWindow, InpCompPct);
      comprimida = (ancho2 < umbral);
     }

   //--- Ruptura del maximo de las InpNRange barras ANTERIORES.
   double maximo = 0.0, vol_medio = 0.0, ma = 0.0;
   bool hay_max = MaxAltos(2, InpNRange, maximo);
   bool hay_vm  = MediaVolumen(2, VOL_MA_N, vol_medio);
   bool hay_ma  = Media(1, InpExitMa, ma);
   double volumen = (double)iTickVolume(_Symbol, _Period, 1);

   bool entrada_cruda = comprimida && hay_max && (c1 > maximo)
                        && hay_vm && (volumen > InpVolMult * vol_medio);

   bool entrada = false, salida = false;

   if(dentro)
     {
      if(c1 > max_corrida) max_corrida = c1;
      double trailing = max_corrida * (1.0 - TRAIL_MULT * ancho_entrada);
      bool por_trailing = (c1 < trailing);
      bool por_media    = hay_ma && (c1 < ma);
      if(por_trailing || por_media)
        {
         salida = true;
         dentro = false;
        }
     }
   else if(entrada_cruda)
     {
      entrada       = true;
      dentro        = true;
      max_corrida   = c1;
      ancho_entrada = ancho2;   // range_width[i-1]
     }

   //--- Conflicto: 0 barras. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
