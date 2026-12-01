//+------------------------------------------------------------------+
//| VOLA_ndx_4h_53c0c076.mq5                                         |
//| Compra tras una vela de capitulacion (rango anomalo y cierre en  |
//| la parte baja) con la tendencia larga intacta en el Nasdaq.      |
//|                                                                  |
//| LA CAPITULACION ES LA BARRA ANTERIOR Y SU ATR ES DE DOS ATRAS    |
//|   `tr.shift(1) > k_atr * atr.shift(2)`: el rango verdadero de   |
//|   i-1 se compara con el ATR que TERMINA en i-2, de modo que la   |
//|   vela anomala no se compara consigo misma. La posicion del      |
//|   cierre tambien es la de i-1. Solo el filtro de tendencia usa   |
//|   la barra i: `close[i] > sma_139[i]`.                           |
//|                                                                  |
//| ENTRADAS CRUDAS Y SIN `continue` EN LA SALIDA                    |
//|   `entries` se devuelve sin filtrar (195 entradas para 183       |
//|   operaciones). La maquina interna comprueba primero la salida   |
//|   y despues, sin `else`, la entrada: la barra que sale puede     |
//|   reentrar internamente. Cuando coinciden, 6 veces, el motor no  |
//|   hace nada; de ahi la guarda.                                   |
//|                                                                  |
//| EL OBJETIVO ES EL MAXIMO DE LA VELA DE CAPITULACION              |
//|   `high[i-1]` fijado en la entrada; sale con `close > objetivo`  |
//|   o con `i - barra_entrada >= hold_max`. Si el rango de i-1 es   |
//|   cero la posicion del cierre es NaN y no hay senal.             |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 6.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNAtr       = 14;                 // n_atr
input double   InpKAtr       = 2.4927293961526433; // k_atr
input double   InpCierreBajo = 0.4460744686203699; // cierre_bajo
input int      InpNTendencia = 139;                // n_tendencia
input int      InpHoldMax    = 5;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro   = false;
int    barras   = 0;
double objetivo = 0.0;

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

//--- Rango verdadero de la barra `desp`.
bool RangoVerdadero(const int desp, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   double p = iClose(_Symbol, _Period, desp + 1);
   if(h <= 0.0 || p <= 0.0) return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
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

   double c1 = iClose(_Symbol, _Period, 1);
   double h2 = iHigh(_Symbol,  _Period, 2);
   double l2 = iLow(_Symbol,   _Period, 2);
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0 || c2 <= 0.0)
      return;

   //--- Rango verdadero de i-1 contra el ATR que termina en i-2.
   double tr2 = 0.0, atr3 = 0.0, sma = 0.0;
   bool hay_tr  = RangoVerdadero(2, tr2);
   bool hay_atr = AtrSimple(3, InpNAtr, atr3);
   bool hay_sma = Media(1, InpNTendencia, sma);

   bool cond_a = hay_tr && hay_atr && (tr2 > InpKAtr * atr3);
   bool cond_b = (h2 > l2) && ((c2 - l2) / (h2 - l2) < InpCierreBajo);
   bool cond_c = hay_sma && (c1 > sma);
   bool entrada = cond_a && cond_b && cond_c;

   bool salida = false;
   if(dentro)
     {
      barras++;                                          // i - barra_entrada
      if(c1 > objetivo || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
        }
     }

   //--- Sin `continue`: la barra que sale puede reentrar internamente.
   if(!dentro && entrada)
     {
      dentro   = true;
      barras   = 0;
      objetivo = h2;
     }

   //--- Conflicto: 6 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
