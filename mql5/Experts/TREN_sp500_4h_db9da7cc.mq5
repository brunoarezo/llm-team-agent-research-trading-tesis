//+------------------------------------------------------------------+
//| TREN_sp500_4h_db9da7cc.mq5                                       |
//| Compra del retroceso en tendencia alcista del S&P 500: regimen   |
//| alcista (media rapida sobre lenta), profundidad del retroceso en |
//| ATR dentro de una banda y barra alcista; sale al superar el      |
//| maximo de referencia, al romperse el regimen o por tiempo.       |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 11 VECES                     |
//|   Las entradas son CRUDAS (1.169 senales para 314 operaciones) y |
//|   el bucle, tras marcar la salida, hace `continue`: el estado    |
//|   interno NO reentra en esa barra, pero la senal cruda se emite. |
//|   `from_signals` sin `conflict_mode` no abre ni cierra ahi; se   |
//|   replica con la guarda. La maquina de estados sigue su propia   |
//|   contabilidad, distinta de la del arnes en esas barras.         |
//|                                                                  |
//| EL MAXIMO DE REFERENCIA INCLUYE LA BARRA QUE DECIDE              |
//|   `high.rolling(pull_n).max()` sin shift: desde la barra 1. En   |
//|   la entrada se CONGELA como objetivo y la salida es             |
//|   `close > objetivo` (estricto).                                 |
//|                                                                  |
//| BANDA DE PROFUNDIDAD Y PLAZO CON CONSTANTES FIJAS                |
//|   `_DEPTH_MAX = 2.5` y `_HOLD_MAX = 30` no son parametros.       |
//|   `depth >= depth_min & depth <= 2.5`; ATR == 0 daria inf o NaN  |
//|   y ninguno cae en la banda.                                     |
//|                                                                  |
//| EL REGIMEN ROTO INCLUYE EL NaN: `not regime_up[i]` con           |
//| `fillna(False)`. Sin medias, el regimen esta roto.               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaFast   = 32;                  // ma_fast
input int      InpMaSlow   = 91;                  // ma_slow
input int      InpAtrN     = 19;                  // atr_n
input int      InpPullN    = 7;                   // pull_n
input double   InpDepthMin = 0.9519743417351579;  // depth_min
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define DEPTH_MAX 2.5
#define HOLD_MAX  30

CTesisArnes arnes;

bool   dentro   = false;
int    barras   = 0;
double objetivo = 0.0;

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

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double abre   = iOpen(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double sma_fast = 0.0, sma_slow = 0.0, atr = 0.0, pull_high = 0.0;
   bool hay_fast = Media(1, InpMaFast, sma_fast);
   bool hay_slow = Media(1, InpMaSlow, sma_slow);
   bool hay_atr  = AtrSimple(1, InpAtrN, atr);
   bool hay_pull = MaxAltos(1, InpPullN, pull_high);   // sin shift: desde la barra 1

   bool regime_up = hay_fast && hay_slow && (sma_fast > sma_slow);
   bool bar_up    = (cierre > abre);

   bool en_banda = false;
   if(hay_pull && hay_atr && atr > 0.0)
     {
      double depth = (pull_high - cierre) / atr;
      en_banda = (depth >= InpDepthMin) && (depth <= DEPTH_MAX);
     }

   bool entrada = regime_up && en_banda && bar_up;

   bool salida = false;
   if(dentro)
     {
      barras++;
      bool hit_target    = (cierre > objetivo);
      bool regime_broken = !regime_up;
      bool timed_out     = barras >= HOLD_MAX;
      if(hit_target || regime_broken || timed_out)
        { salida = true; dentro = false; barras = 0; objetivo = 0.0; }
     }
   //--- `continue` tras la salida: la barra que sale no reentra.
   if(!dentro && entrada && !salida)
     { dentro = true; barras = 0; objetivo = pull_high; }

   //--- Conflicto: 11 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
