//+------------------------------------------------------------------+
//| CALE_eurjpy_4h_a987104f.mq5                                      |
//| Prima de arranque de semana en eurjpy 4h: compra la primera      |
//| barra de la semana cuando el cierre previo quedo bajo su media   |
//| movil; suelta por stop de ATR congelado en la entrada o por      |
//| hold_bars barras.                                                 |
//|                                                                  |
//| "ARRANQUE DE SEMANA" ES UN CAMBIO DE weekday HACIA ABAJO          |
//|   new_week_start = (weekday < weekday.shift(1)) | weekday.shift  |
//|   (1).isna(). weekday.shift(1) es el dia de la barra UNA barra   |
//|   atras en el tiempo (desp+1 en este port).                      |
//|                                                                  |
//| LA CONDICION DE ENTRADA MIRA LA BARRA ANTERIOR, NO LA ACTUAL      |
//|   close_vals[i-1] < ma_vals[i-1]: el cierre y la media que        |
//|   deciden son los de la barra previa (desp+1), no los de la      |
//|   barra de arranque de semana (desp).                            |
//|                                                                  |
//| LA MEDIA ES SIN DESPLAZAR, EL ATR TAMBIEN                        |
//|   close_ma = close.rolling(ma_period).mean() y atr =              |
//|   tr.rolling(atr_period).mean() (clasico, media SIMPLE, nunca     |
//|   Wilder): las dos ventanas terminan en la propia barra que se   |
//|   consulta (sin shift adicional), por eso en la entrada se pide   |
//|   la ma/atr DE desp+1, no la de desp.                            |
//|                                                                  |
//| EL STOP USA EL ATR Y EL MINIMO DE LA BARRA DE ENTRADA, CONGELADOS |
//|   entry_low = low[entry_idx], entry_atr = atr[entry_idx] (sin     |
//|   desplazar, de la propia barra de arranque). Sin ATR valido el  |
//|   stop queda en -inf (nunca salta, solo queda el plazo).         |
//|                                                                  |
//| EL ESTADO SE CALIENTA sobre la historia anterior al arranque     |
//| desplazado del tester, acotada a InpDesde y sin operar.          |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpMaPeriod  = 28;                      // ma_period
input int      InpHoldBars  = 6;                       // hold_bars
input int      InpAtrPeriod = 5;                       // atr_period
input double   InpAtrMult   = 3.352372525915986;       // atr_mult
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_pos     = false;
double g_entry_low  = 0.0;
double g_entry_atr  = 0.0;
bool   g_hay_atr    = false;
int    g_barras     = 0;
bool   g_caliente   = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MediaCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE de `n` barras terminando EN `desp` (incluye
//--- la propia barra `desp`, como el fuente: sin shift adicional).
bool AtrSimpleEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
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

//--- weekday en convencion pandas (lunes=0...domingo=6).
int WeekdayPy(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(-1);
   MqlDateTime st; TimeToStruct(t, st);
   return((st.day_of_week + 6) % 7);
  }

//--- Arranque de semana en `desp`: weekday baja respecto de la barra
//--- anterior (desp+1), o no existe barra anterior.
bool EsArranqueSemana(const int desp)
  {
   int wd = WeekdayPy(desp);
   if(wd < 0) return(false);
   int wdPrev = WeekdayPy(desp + 1);
   if(wdPrev < 0) return(true);         // sin barra anterior: NaN -> True
   return(wd < wdPrev);
  }

//+------------------------------------------------------------------+
//| Evalua la barra cerrada `desp` y avanza la maquina de estados.   |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);
   double l1 = iLow(_Symbol, _Period, desp);

   //--- Salida primero: el fuente evalua "if in_position" antes de la entrada.
   if(g_en_pos)
     {
      g_barras++;
      double stopLevel = g_hay_atr ? (g_entry_low - InpAtrMult * g_entry_atr) : -DBL_MAX;
      bool hitStop  = g_hay_atr && (l1 < stopLevel);
      bool timeExit = (g_barras >= InpHoldBars);
      if(hitStop || timeExit)
        {
         salida   = true;
         g_en_pos = false;
        }
      return(true);
     }

   //--- Entrada: arranque de semana con el cierre previo bajo su media.
   if(!EsArranqueSemana(desp))
      return(true);

   double cPrev = iClose(_Symbol, _Period, desp + 1);
   double maPrev = 0.0;
   bool hayMaPrev = MediaCierresEn(desp + 1, InpMaPeriod, maPrev);
   if(cPrev <= 0.0 || !hayMaPrev)
      return(true);

   if(cPrev < maPrev)
     {
      entrada     = true;
      g_en_pos    = true;
      g_entry_low = l1;
      g_hay_atr   = AtrSimpleEn(desp, InpAtrPeriod, g_entry_atr);
      g_barras    = 0;
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CALE_a987104f: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
