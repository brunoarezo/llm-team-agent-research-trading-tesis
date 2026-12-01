//+------------------------------------------------------------------+
//| VOLA_nvda_1h_3bdb2d0e.mq5                                        |
//| Ruptura del rango de apertura de la sesion en NVDA: compra si el |
//| cierre supera el maximo de los `or_bars` primeros tramos del dia |
//| mas un multiplo de ATR; una sola entrada por dia, cierre forzado  |
//| al final de la sesion.                                            |
//|                                                                  |
//| EL DIA SE DETECTA COMPARANDO LA BARRA QUE SE FORMA CONTRA LA QUE  |
//| DECIDE: no hay tabla de calendario de sesiones en MT5, pero el    |
//|   fuente solo necesita saber si la barra 1 es la ULTIMA de su dia,|
//|   y eso equivale a que la barra 0 (la que se esta formando ahora, |
//|   su fecha SI es valida aunque su precio no lo sea) caiga en otra |
//|   fecha calendario. Mismo truco para detectar el PRIMER tramo.    |
//|                                                                  |
//| EL ATR NO VA DESPLAZADO: `atr = tr.rolling(atr_n).mean()` incluye |
//|   la barra que decide, igual que el nivel de ruptura que lo usa.  |
//|                                                                  |
//| UNA SOLA ENTRADA POR DIA, Y UN CIERRE DE DIA "SILENCIOSO"         |
//|   `entered_today` bloquea reentradas el resto del dia aunque la   |
//|   posicion ya se haya cerrado. Si cambia el dia con la posicion   |
//|   todavia abierta (no deberia pasar: el cierre de sesion ya la    |
//|   habria cerrado) el fuente solo apaga `in_position` SIN marcar   |
//|   una salida -- no se puede replicar sin desincronizar al arnes,  |
//|   y no deberia dispararse nunca porque el cierre de sesion cubre  |
//|   todas las barras.                                               |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpOrBars   = 1;                     // or_bars
input double   InpKAtr     = 0.792321092866469;     // k_atr
input int      InpAtrN     = 7;                      // atr_n
input int      InpHoldBars = 6;                      // hold_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

datetime g_dia          = 0;      // dia calendario de la barra 1 actual
int      g_en_dia        = -1;     // posicion dentro del dia (0 = primera)
double   g_or_high        = 0.0;
double   g_or_low         = 0.0;
bool     g_entrado_hoy    = false;
int      g_barras         = 0;
datetime g_dia_entrada    = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t)
  {
   MqlDateTime dt;
   TimeToStruct(t, dt);
   dt.hour = 0; dt.min = 0; dt.sec = 0;
   return(StructToTime(dt));
  }

//--- ATR de media SIMPLE de `n` barras terminando en `desp` (sin desplazar).
bool AtrSimpleAqui(const int desp, const int n, double &salida)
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
   double h1 = iHigh(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   datetime dia_hoy = DiaDe(iTime(_Symbol, _Period, 1));
   datetime dia_forming = DiaDe(iTime(_Symbol, _Period, 0));

   if(dia_hoy != g_dia)
     {
      g_dia       = dia_hoy;
      g_en_dia     = 0;
      g_entrado_hoy = false;
     }
   else
      g_en_dia++;

   //--- Rango de apertura: se construye mientras en_dia < or_bars.
   if(g_en_dia < InpOrBars)
     {
      if(g_en_dia == 0) { g_or_high = h1; g_or_low = l1; }
      else { g_or_high = MathMax(g_or_high, h1); g_or_low = MathMin(g_or_low, l1); }
     }
   bool or_listo = (g_en_dia >= InpOrBars);

   bool es_fin_sesion  = (dia_forming != dia_hoy);
   bool no_es_ultima   = !es_fin_sesion;

   double atr = 0.0;
   bool hay_atr = AtrSimpleAqui(1, InpAtrN, atr);

   bool raw_entrada = or_listo && no_es_ultima && hay_atr
                       && (c1 > (g_or_high + InpKAtr * atr));

   bool entrada = false, salida = false;

   if(arnes.Abierto())
     {
      g_barras++;
      bool stop_hit  = (c1 < g_or_low);
      bool time_stop = (g_barras >= InpHoldBars);
      bool nuevo_dia = (dia_hoy != g_dia_entrada);

      if(nuevo_dia)
        {
         // Rama defensiva del fuente: no deberia alcanzarse nunca, porque
         // es_fin_sesion ya habria cerrado la posicion el dia anterior.
         ;
        }
      else
         if(stop_hit || es_fin_sesion || time_stop)
            salida = true;
     }
   else
     {
      if(!g_entrado_hoy && raw_entrada)
        {
         entrada = true;
         g_barras = 0;
         g_dia_entrada = dia_hoy;
         g_entrado_hoy = true;
        }
     }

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
