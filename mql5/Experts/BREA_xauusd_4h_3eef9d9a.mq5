//+------------------------------------------------------------------+
//| BREA_xauusd_4h_3eef9d9a.mq5                                      |
//| Momentum de continuacion tras ruptura de maximos en el oro con   |
//| filtro de tendencia.                                             |
//|                                                                  |
//| LA TENDENCIA COMPARA LA MEDIA CONSIGO MISMA, 124 BARRAS ATRAS    |
//|   `ma > ma.shift(trend_ma)`: el desplazamiento es del MISMO      |
//|   tamano que la ventana de la media. Hacen falta dos medias de   |
//|   124 barras separadas por 124 barras, o sea 248 de historia.    |
//|                                                                  |
//| EL ATR ES DE 14 FIJO, no `trend_ma` ni `exit_n`: no aparece en   |
//|   el PARAM_SPACE y es facil sustituirlo por el entero a mano.    |
//|                                                                  |
//| LAS DOS SALIDAS SON DE NATURALEZA DISTINTA                       |
//|   La de canal es CRUDA —se emite haya o no posicion— y la de     |
//|   stop solo existe estando dentro, porque necesita el precio de  |
//|   entrada. El fuente las une con un OR al final.                 |
//|                                                                  |
//| El stop se compara con el CIERRE y usa el ATR VIGENTE, no el de  |
//| la entrada: es de los pocos ports donde el nivel se mueve.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpBreakoutN = 15;                  // breakout_n
input int      InpTrendMa   = 124;                 // trend_ma
input int      InpExitN     = 5;                   // exit_n
input double   InpAtrStop   = 3.7399167264228517;  // atr_stop
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_FIJO 14

CTesisArnes arnes;

bool   dentro = false;
double p_ent  = 0.0;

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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double max_prev = 0.0, min_sal = 0.0, ma = 0.0, ma_ref = 0.0, atr = 0.0;
   bool hay_max = MaxAltos(2, InpBreakoutN, max_prev);
   bool hay_min = MinBajos(2, InpExitN, min_sal);
   bool hay_ma  = Media(1, InpTrendMa, ma);
   //--- La media de hace `trend_ma` barras. Ver la cabecera.
   bool hay_ref = Media(1 + InpTrendMa, InpTrendMa, ma_ref);
   bool hay_atr = AtrSimple(1, ATR_FIJO, atr);

   bool entrada = hay_max && hay_ma && hay_ref
                  && cierre > max_prev && cierre > ma && ma > ma_ref;

   bool quiebre = hay_min && (cierre < min_sal);
   bool golpe = false;

   if(dentro)
     {
      golpe = hay_atr && (cierre <= p_ent - InpAtrStop * atr);
      if(golpe || quiebre)
        { dentro = false; p_ent = 0.0; }
     }
   else
     {
      if(entrada)
        { dentro = true; p_ent = cierre; }
     }

   bool salida = quiebre || golpe;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
