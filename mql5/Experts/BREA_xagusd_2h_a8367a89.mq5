//+------------------------------------------------------------------+
//| BREA_xagusd_2h_a8367a89.mq5                                      |
//| Continuacion de ruptura en la plata con filtro de contraccion.   |
//|                                                                  |
//| LA VENTANA DE SALIDA ES LA MITAD DE LA DE ENTRADA                |
//|   `exit_lookback = max(1, n_breakout // 2)` = 6, y no aparece en |
//|   el PARAM_SPACE. Usar `n_breakout` para las dos —el error       |
//|   natural— haria la salida el doble de lenta.                    |
//|                                                                  |
//| LOS DOS RANGOS SE DESPLAZAN, PERO EL LARGO PROMEDIA EL CRUDO     |
//|   `short = tr.rolling(m).mean().shift(1)` y                      |
//|   `long = tr.rolling(m).mean().rolling(4m).mean().shift(1)`.     |
//|   El largo promedia la serie corta SIN desplazar y desplaza el   |
//|   resultado una sola vez. Desplazar antes de promediar cambia    |
//|   la ventana entera.                                             |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA ULTIMA SENAL, NO DESDE LA POSICION      |
//|   `np.where(entries, arange, nan).ffill()`: se reinicia en cada  |
//|   senal de entrada, haya abierto el motor o no.                  |
//|                                                                  |
//| LAS SALIDAS SON CRUDAS: se emiten aunque no haya posicion.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNBreakout  = 13;                 // n_breakout
input int      InpMRange     = 20;                 // m_range
input double   InpContraccion = 0.8817813965726333; // contraction_factor
input int      InpMaxHold    = 44;                 // max_hold
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int g_desde = -1;      // barras desde la ultima SENAL de entrada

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

//--- Maximo de `n` maximos y minimo de `n` minimos terminando en `desp`.
bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//--- Rangos verdaderos de `n` barras terminando en `desp`, del mas antiguo al
//--- mas reciente. Necesita una barra extra para el primer cierre previo.
bool RangosVerdaderos(const int desp, const int n, double &tr[])
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   ArrayResize(tr, n);
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      tr[k - 1] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
  {
   double tr[];
   if(!RangosVerdaderos(desp, n, tr)) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += tr[k];
   salida = s / n;
   return(true);
  }

//--- Media de los rangos verdaderos de `n` barras terminando en `desp`.
bool RangoMedio(const int desp, const int n, double &salida)
  {
   return(AtrSimple(desp, n, salida));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   if(g_desde >= 0)
      g_desde++;

   int salida_lb = (int)MathMax(1, InpNBreakout / 2);

   //--- Rango corto: el de la barra 2, o sea la serie desplazada una barra.
   double corto = 0.0;
   bool hay_corto = RangoMedio(2, InpMRange, corto);

   //--- Rango largo: media de los 4*m rangos cortos que terminan en la barra 2.
   double largo = 0.0;
   bool hay_largo = true;
   int ventana_larga = 4 * InpMRange;
   double suma = 0.0;
   for(int k = 0; k < ventana_larga && hay_largo; k++)
     {
      double v = 0.0;
      if(RangoMedio(2 + k, InpMRange, v)) suma += v;
      else hay_largo = false;
     }
   if(hay_largo)
      largo = suma / ventana_larga;

   double max_prev = 0.0, min_prev = 0.0;
   bool hay_max = MaxAltos(2, InpNBreakout, max_prev);
   bool hay_min = MinBajos(2, salida_lb, min_prev);

   bool entrada = hay_max && hay_corto && hay_largo
                  && cierre > max_prev
                  && corto < largo * InpContraccion;

   if(entrada)
      g_desde = 0;

   bool por_precio = hay_min && (cierre < min_prev);
   bool por_tiempo = (g_desde >= 0) && (g_desde >= InpMaxHold);
   bool salida = por_precio || por_tiempo;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
