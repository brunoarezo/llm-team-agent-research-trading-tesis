//+------------------------------------------------------------------+
//| MEAN_ndx_4h_c465f6f6.mq5                                         |
//| Port de "Reversion a la media del retroceso profundo en          |
//| tendencia alcista intacta en ndx 4h con filtro de amplitud de    |
//| tics".                                                           |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA ENTRADA ES CRUDA; LA SALIDA LLEVA MAQUINA DE ESTADOS CON else |
//|   `entries` se devuelve sin filtrar (327 crudas para 154         |
//|   operaciones). `exits` sale de un bucle `if en_posicion: ...    |
//|   else: if entries: ...`: la barra que cierra el seguimiento NO  |
//|   lo reabre, aunque traiga entrada cruda. `siguiendo` es ese     |
//|   `en_posicion`, no el estado del arnes.                         |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 4 VECES                      |
//|   El motor no abre ni cierra ahi. La maquina de estados del      |
//|   fuente si cierra y no reabre; el arnes sigue dentro hasta la   |
//|   siguiente salida. Los dos estados se llevan por separado.      |
//|                                                                  |
//| VENTANAS FIJAS EN EL FUENTE: 100, 50 Y 30                        |
//|   La volatilidad es `pct_change().rolling(100).std()` (ddof=1,   |
//|   101 cierres), el volumen medio es `rolling(50).mean()` y el    |
//|   tope de barras es `max_bars = 30`. Ninguno es parametro.       |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS                                         |
//|   `ratio_volumen = volume / vol_media50`, ambos con la barra 1   |
//|   incluida. `iTickVolume`, no `iRealVolume`.                     |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpMaLento  = 247;                 // media lenta (ma_lento)
input int      InpMaRapido = 26;                  // media rapida de salida (ma_rapido)
input int      InpPullN    = 6;                   // barras del retroceso (pull_n)
input double   InpKPull    = 2.159327391135626;   // multiplo de la volatilidad (k_pull)
input double   InpVolMult  = 1.238258456598151;   // razon minima de volumen (vol_mult)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

// Fijos del fuente.
#define VOL_N     100
#define VOLUMEN_N 50
#define MAX_BARS  30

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

//--- Desviacion muestral (ddof=1) de `n` retornos simples que terminan
//--- en `desp`. Hacen falta n+1 cierres.
bool StdRetornos(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   double m = 0.0;
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] == 0.0) return(false);
      r[k - 1] = c[k] / c[k - 1] - 1.0;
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

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double ma_lenta, ma_rapida, sd, vol_media;
   bool hay_lenta  = MediaCierres(1, InpMaLento, ma_lenta);
   bool hay_rapida = MediaCierres(1, InpMaRapido, ma_rapida);
   bool hay_sd     = StdRetornos(1, VOL_N, sd);
   bool hay_volmed = MediaVolumen(1, VOLUMEN_N, vol_media);

   double c_previo = iClose(_Symbol, _Period, 1 + InpPullN);
   bool hay_ret = c_previo > 0.0;
   double ret_acum = hay_ret ? (cierre / c_previo - 1.0) : 0.0;

   // `volume / vol_media50 > vol_mult`. Con media 0 pandas da inf (o NaN
   // si el volumen tambien es 0): inf > vol_mult es cierto.
   double v_act = (double)iTickVolume(_Symbol, _Period, 1);
   bool pico_volumen = false;
   if(hay_volmed)
     {
      if(vol_media > 0.0) pico_volumen = (v_act / vol_media) > InpVolMult;
      else                pico_volumen = (v_act > 0.0);
     }

   // Entrada CRUDA, como la devuelve el fuente.
   bool entrada = hay_lenta && (cierre > ma_lenta)
                  && hay_ret && hay_sd && (ret_acum < -InpKPull * sd)
                  && pico_volumen;

   bool salida_media = hay_rapida && (cierre > ma_rapida);

   bool salida = false;
   if(siguiendo)
     {
      barras_dentro++;
      if(salida_media || barras_dentro >= MAX_BARS)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }
   else
     {
      if(entrada)
        {
         siguiendo = true;
         barras_dentro = 0;
        }
     }

   //--- Conflicto: 4 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
