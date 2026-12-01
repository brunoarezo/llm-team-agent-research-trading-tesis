//+------------------------------------------------------------------+
//| BREA_xauusd_2h_fa4941c7.mq5                                      |
//| Ruptura del rango de compresion de volatilidad en el oro con     |
//| stop de arrastre por ATR.                                        |
//|                                                                  |
//| LA COMPRESION USA LA *MEDIANA* DEL ATR, NO SU MEDIA              |
//|   `atr.rolling(n_ref).median()`. Con 31 barras la mediana y la   |
//|   media se separan en cuanto hay un pico de volatilidad, que es  |
//|   justo cuando la condicion decide. Sustituirla por la media es  |
//|   el error natural —todo lo demas en este repo son medias— y no  |
//|   da error.                                                      |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: EL MOTOR NO HACE NADA        |
//|   Las entradas son crudas y las salidas vienen de la maquina de  |
//|   estados, asi que coinciden en 29 barras. `from_signals` se     |
//|   llama sin `conflict_mode` y en esas barras no abre ni cierra.  |
//|   Sin la guarda el port cerraria ahi y divergiria 29 veces.      |
//|                                                                  |
//| EL STOP DE ARRASTRE USA EL ATR VIGENTE, no el de la entrada.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNAtr     = 10;                 // n_atr
input int      InpNRef     = 31;                 // n_ref
input int      InpNRango   = 11;                 // n_rango
input double   InpAtrMult  = 4.324370158218048;  // atr_mult
input int      InpHoldMax  = 10;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double pico   = 0.0;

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

//--- Mediana de los `n_ref` ATR que terminan en la barra 1.
bool MedianaAtr(double &salida)
  {
   double v[];
   ArrayResize(v, InpNRef);
   for(int k = 0; k < InpNRef; k++)
      if(!AtrSimple(1 + k, InpNAtr, v[k]))
         return(false);
   ArraySort(v);
   int m = InpNRef / 2;
   salida = (InpNRef % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double atr = 0.0, mediana = 0.0, max_prev = 0.0;
   bool hay_atr = AtrSimple(1, InpNAtr, atr);
   bool hay_med = MedianaAtr(mediana);
   bool hay_max = MaxAltos(2, InpNRango, max_prev);

   bool entrada = hay_atr && hay_med && hay_max
                  && atr < mediana && cierre > max_prev;

   bool salida = false;

   if(dentro)
     {
      barras++;
      if(cierre > pico)
         pico = cierre;
      double trail = hay_atr ? pico - InpAtrMult * atr : -DBL_MAX;
      if(cierre < trail || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; pico = 0.0; }
     }
   else
     {
      if(entrada)
        { dentro = true; barras = 0; pico = cierre; }
     }

   //--- Conflicto: el motor ignora las dos senales. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
