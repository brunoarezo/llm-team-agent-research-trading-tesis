//+------------------------------------------------------------------+
//| MEAN_ni225_4h_9a7297cc.mq5                                       |
//| Port de "Reversion de sobreextension de varios dias del Nikkei   |
//| medida contra su propia dispersion, entrando en la reapertura y  |
//| no en el hueco".                                                 |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL z ES RETORNO LOGARITMICO SOBRE DESVIACION MUESTRAL ESCALADA   |
//|   `R = log(close/close.shift(lookback_n))`,                      |
//|   `S = log(close/close.shift(1)).rolling(vol_n).std()` (ddof=1,  |
//|   vol_n+1 cierres), `z = R / (S*sqrt(lookback_n))`. Denominador  |
//|   cero es NaN (`replace(0, nan)`) y no entra.                    |
//|                                                                  |
//| EL MINIMO DE REFERENCIA EXCLUYE LA BARRA QUE DECIDE              |
//|   `close.shift(1).rolling(lookback_n).min()`: cierres de la      |
//|   barra 2 a la lookback_n+1. La entrada pide `close > ese        |
//|   minimo`, es decir, que la barra no sea un minimo nuevo.        |
//|                                                                  |
//| LA MEDIA DE SALIDA SI INCLUYE LA BARRA                           |
//|   `close.rolling(lookback_n).mean()` sin shift, mismas           |
//|   lookback_n barras pero terminando en la 1.                     |
//|                                                                  |
//| ENTRADAS Y SALIDAS FILTRADAS POR EL ESTADO                       |
//|   `if not in_position: ... else: ...`. Medido: 135 entradas, 135 |
//|   salidas, 0 conflictos.                                         |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpLookbackN = 12;                  // barras del tramo (lookback_n)
input int      InpVolN      = 48;                  // ventana de la dispersion (vol_n)
input double   InpKEntrada  = 1.431142964968215;   // umbral de z (k_entrada)
input int      InpHoldMax   = 30;                  // tope de barras en posicion (hold_max)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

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

//--- Minimo de `n` cierres terminando en `desp`.
bool MinimoCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

//--- Desviacion muestral (ddof=1) de `n` retornos logaritmicos que
//--- terminan en `desp`. Hacen falta n+1 cierres.
bool StdLogRetornos(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   double m = 0.0;
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0 || c[k] <= 0.0) return(false);
      r[k - 1] = MathLog(c[k] / c[k - 1]);
      m += r[k - 1];
     }
   m /= n;
   double s2 = 0.0;
   for(int j = 0; j < n; j++)
     {
      double dv = r[j] - m;
      s2 += dv * dv;
     }
   salida = MathSqrt(s2 / (n - 1));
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

   // z = R / (S * sqrt(lookback_n)); denominador 0 -> NaN.
   bool hay_z = false;
   double z = 0.0;
   double c_previo = iClose(_Symbol, _Period, 1 + InpLookbackN);
   double sd;
   if(c_previo > 0.0 && StdLogRetornos(1, InpVolN, sd))
     {
      double denom = sd * MathSqrt((double)InpLookbackN);
      if(denom != 0.0)
        {
         z = MathLog(cierre / c_previo) / denom;
         hay_z = true;
        }
     }

   double minimo, sma;
   bool hay_min = MinimoCierres(2, InpLookbackN, minimo);   // shift(1)
   bool hay_sma = MediaCierres(1, InpLookbackN, sma);

   bool entrada_cruda = hay_z && (z < -InpKEntrada) && hay_min && (cierre > minimo);

   bool entrada = false, salida = false;

   if(!siguiendo)
     {
      if(entrada_cruda)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      bool por_sma    = hay_sma && (cierre > sma);
      bool por_tiempo = barras_dentro >= InpHoldMax;
      if(por_sma || por_tiempo)
        {
         salida = true;
         siguiendo = false;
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
