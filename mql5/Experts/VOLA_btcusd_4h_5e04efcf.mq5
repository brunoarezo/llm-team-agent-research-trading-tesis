//+------------------------------------------------------------------+
//| VOLA_btcusd_4h_5e04efcf.mq5                                      |
//| Continuacion tras compresion extrema de rango diario en BTCUSD:  |
//| ruptura de n_break barras con compresion de TR reciente; salida  |
//| por ruptura bajista opuesta o por plazo.                         |
//|                                                                  |
//| "RECIENTE" MIRA DOS BARRAS ATRAS, NO UNA                         |
//|   `is_compressed.shift(1) | is_compressed.shift(2)`: la barra    |
//|   de hoy usa la compresion evaluada en la barra 2 O en la barra  |
//|   3 (cada una ya es, de por si, una condicion sobre AYER de esa  |
//|   barra: `is_compressed` compara el TR de la barra anterior con  |
//|   la mediana de las n_range barras previas a esa).                |
//|                                                                  |
//| LA MEDIANA DE TR TAMBIEN VA DESPLAZADA UN PASO MAS                |
//|   `tr.rolling(n_range).median().shift(1)`: para IC(desp), el TR  |
//|   de referencia y su ventana de mediana estan en desp+1..        |
//|   desp+n_range, nunca incluyen la barra desp.                    |
//|                                                                  |
//| MAQUINA DE ESTADOS if/else: entra si no hay posicion y rompe al   |
//| alza en compresion reciente; sale por ruptura bajista o por       |
//| hold_bars. 0 conflictos.                                          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNRange   = 46;                   // n_range
input double   InpCompMult = 0.7232674743059706;   // comp_mult
input int      InpNBreak   = 38;                   // n_break
input int      InpHoldBars = 9;                    // hold_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- True Range de `n` barras terminando en `desp`, de la mas antigua (0)
//--- a la mas reciente (n-1).
bool RangoVerdaderoVentana(const int desp, const int n, double &tr[])
  {
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, n, h)   != n) return(false);
   if(CopyLow(_Symbol,   _Period, desp, n, l)   != n) return(false);
   if(CopyClose(_Symbol, _Period, desp, n + 1, c) != n + 1) return(false);
   ArrayResize(tr, n);
   for(int k = 0; k < n; k++)
     {
      // c[k] es el cierre PREVIO a h[k]/l[k]: ver la correspondencia de
      // offsets entre CopyHigh/CopyLow (n elementos) y CopyClose (n+1).
      tr[k] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - c[k]), MathAbs(l[k] - c[k])));
     }
   return(true);
  }

double MedianaDe(const double &v[], const int n)
  {
   double s[];
   ArrayResize(s, n);
   ArrayCopy(s, v, 0, 0, n);
   ArraySort(s);
   int m = n / 2;
   return((n % 2 == 1) ? s[m] : 0.5 * (s[m - 1] + s[m]));
  }

//--- is_compressed evaluado "en la barra" `desp`: compara el TR de la
//--- barra desp+1 contra comp_mult * mediana(TR en desp+1..desp+n_range).
bool IsCompressed(const int desp, bool &salida)
  {
   double tr[];
   if(!RangoVerdaderoVentana(desp + 1, InpNRange, tr)) return(false);
   double last_range = tr[InpNRange - 1];   // el mas reciente = offset desp+1
   double mediana = MedianaDe(tr, InpNRange);
   salida = last_range < (InpCompMult * mediana);
   return(true);
  }

//--- Maximo/minimo de `n` altos/bajos terminando en `desp`.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   bool ic2 = false, ic3 = false;
   bool hay_ic2 = IsCompressed(2, ic2);
   bool hay_ic3 = IsCompressed(3, ic3);
   bool compressed_recent = (hay_ic2 && ic2) || (hay_ic3 && ic3);

   double upper_break = 0.0, lower_break = 0.0;
   bool hay_up = MaxAltos(2, InpNBreak, upper_break);
   bool hay_lo = MinBajos(2, InpNBreak, lower_break);

   bool breakout_up   = hay_up && (c1 > upper_break);
   bool breakout_down = hay_lo && (c1 < lower_break);

   bool raw_entrada = breakout_up && compressed_recent;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(raw_entrada)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      if(breakout_down || barras >= InpHoldBars)
        { salida = true; dentro = false; barras = 0; }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
