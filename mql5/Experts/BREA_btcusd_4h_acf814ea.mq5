//+------------------------------------------------------------------+
//| BREA_btcusd_4h_acf814ea.mq5                                      |
//| Ruptura tras compresion en btcusd 4h: el cierre supera el maximo |
//| de cierres de donchian_win barras, el ATR corto esta en la parte |
//| baja de su historia reciente y la barra cierra fuerte; compra en |
//| la barra SIGUIENTE a la ruptura. Suelta por cierre bajo el minimo|
//| de trail_win barras o a hold_max barras.                         |
//|                                                                  |
//| LA ENTRADA ES LA RUPTURA DESPLAZADA UNA BARRA                    |
//|   entries = breakout_confirmed.shift(1): la barra que decide la  |
//|   entrada (desp) es la siguiente a la ruptura (desp+1), y el     |
//|   motor ejecuta en la apertura de la otra. El port evalua la     |
//|   ruptura en desp+1.                                             |
//|                                                                  |
//| EL PERCENTIL ES EL RANGO DE LA ULTIMA OBSERVACION                |
//|   atr_comp = media SIMPLE del True Range de comp_win barras (la  |
//|   primera barra del archivo tiene TR = high - low). atr_pctrank =|
//|   rolling(donchian_win).apply: proporcion de las donchian_win    |
//|   ATR de la ventana que son <= la ultima (incluida ella misma),  |
//|   y NaN si falta alguna. Debe ser < comp_pct.                    |
//|                                                                  |
//| CIERRE FUERTE: (close - low) / (high - low) > 0,6, fijo en el    |
//| fuente; rango cero da NaN y la ruptura es falsa.                 |
//|                                                                  |
//| EL MAXIMO DE RUPTURA Y EL MINIMO DE SALIDA EXCLUYEN LA BARRA     |
//|   donchian_high = close.shift(1).rolling(donchian_win).max() y   |
//|   trail_low = low.shift(1).rolling(trail_win).min(): ventanas    |
//|   desp+1 .. desp+n. El de salida es de MINIMOS, no de cierres.   |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 3 VECES                      |
//|   `entries` es la serie cruda; `exits` sale de un bucle propio   |
//|   que hace `continue` al salir (no reentra en esa barra). El     |
//|   motor ignora las dos y SIGUE dentro mientras el bucle ya quedo |
//|   fuera; el port lleva el estado del bucle separado del arnes y  |
//|   aplica la guarda.                                              |
//|                                                                  |
//| EL ESTADO SE CALIENTA: el bucle de salida (en_posicion, barras)  |
//| se repasa sobre la historia previa al arranque desplazado del    |
//| tester, acotada a InpDesde, sin operar.                          |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianWin = 47;                    // donchian_win
input int      InpCompWin     = 10;                    // comp_win
input double   InpCompPct     = 0.5347646194212297;    // comp_pct
input int      InpTrailWin    = 22;                    // trail_win
input int      InpHoldMax     = 40;                    // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// Fija del fuente: strong_close = close_pos > 0.6.
#define CIERRE_FUERTE 0.6

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- atr_pctrank del fuente en la barra `desp`.
bool RangoPercentilAtr(const int desp, double &salida)
  {
   int W = InpDonchianWin, n = InpCompWin;
   if(W < 1 || n < 1) return(false);
   int necesarias = W + n;                         // W medias de n TR, y un cierre previo para el TR mas viejo
   int disponibles = Bars(_Symbol, _Period) - desp;
   int m = MathMin(necesarias, disponibles);
   //--- Con una barra menos solo vale si es la primera del archivo (TR = high - low).
   if(m < necesarias - 1) return(false);
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, m, h) != m) return(false);
   if(CopyLow(_Symbol,   _Period, desp, m, l) != m) return(false);
   if(CopyClose(_Symbol, _Period, desp, m, c) != m) return(false);   // ascendente: [m-1] es desp

   double tr[];
   ArrayResize(tr, m);
   tr[0] = h[0] - l[0];
   for(int k = 1; k < m; k++)
     {
      double p = c[k - 1];
      tr[k] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   //--- Si m == necesarias, tr[0] no tiene su cierre previo y no se usa.
   int primero = (m == necesarias) ? 1 : 0;

   double atr[];
   ArrayResize(atr, W);
   for(int j = 0; j < W; j++)
     {
      int fin = m - W + j;                         // ultima barra de la media j
      int ini = fin - n + 1;
      if(ini < primero) return(false);
      double s = 0.0;
      for(int k = ini; k <= fin; k++) s += tr[k];
      atr[j] = s / n;
     }
   double ultimo = atr[W - 1];
   int cuenta = 0;
   for(int j = 0; j < W; j++)
      if(atr[j] <= ultimo) cuenta++;
   salida = (double)cuenta / W;
   return(true);
  }

//--- breakout_confirmed del fuente en la barra `desp`.
bool RupturaConfirmada(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   int W = InpDonchianWin;
   if(W < 1) return(false);
   double cs[];
   if(CopyClose(_Symbol, _Period, desp + 1, W, cs) != W) return(false);
   double maximo = cs[ArrayMaximum(cs)];
   if(!(c > maximo)) return(false);

   double rango = h - l;
   if(rango == 0.0) return(false);
   if(!((c - l) / rango > CIERRE_FUERTE)) return(false);

   double pct;
   if(!RangoPercentilAtr(desp, pct)) return(false);
   return(pct < InpCompPct);
  }

bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   entrada = RupturaConfirmada(desp + 1);          // cruda: breakout_confirmed.shift(1)

   if(g_en_pos)
     {
      g_barras++;
      bool trail = false;
      int n = InpTrailWin;
      double ls[];
      if(n >= 1 && CopyLow(_Symbol, _Period, desp + 1, n, ls) == n)
         trail = c < ls[ArrayMinimum(ls)];
      if(trail || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
         return(true);                              // `continue`: no reentra en esta barra
        }
     }

   if(!g_en_pos && entrada)
     {
      g_en_pos = true;
      g_barras = 0;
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
   Print("BREA_acf814ea: calentamiento sobre ", repasadas, " barras previas (en posicion: ", g_en_pos, ")");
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

   //--- Conflicto: 3 barras. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
