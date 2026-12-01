//+------------------------------------------------------------------+
//| BREA_btcusd_4h_df8bfd70.mq5                                      |
//| Ruptura del maximo de cierres de chan_window barras en btcusd 4h |
//| tras una compresion previa del canal y con cierre fuerte dentro  |
//| de su propio rango; suelta por ruptura del canal corto de salida |
//| o por max_hold barras.                                           |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 3 VECES                      |
//|   "entries" es el crudo (breakout & was_squeezed & strong_close) |
//|   y "exits" sale de un bucle aparte con su propio in_position /  |
//|   bars_in_trade. Las dos series son independientes: el port deja |
//|   la entrada SIN gatear por el estado propio para que esas 3     |
//|   coincidencias puedan aparecer, igual que en el fuente.         |
//|                                                                  |
//| EL PERCENTIL ES DE INTERPOLACION LINEAL, COMO pandas.quantile()  |
//|   squeeze_threshold = chan_width.shift(1).rolling(500,           |
//|   min_periods=50).quantile(squeeze_pct/100). El port mantiene un |
//|   anillo de las ultimas 500 anchuras de canal YA VISTAS (se      |
//|   empuja la de esta barra DESPUES de usar el umbral, para que la |
//|   ventana excluya la propia anchura de la barra que decide,      |
//|   igual que el shift(1)) y calcula el percentil por interpolacion|
//|   lineal (Percentil()), no el mas cercano.                       |
//|                                                                  |
//| chan_width Y EL CANAL DE ENTRADA USAN VENTANAS SHIFT(1) PROPIAS  |
//|   prior_close_max, roll_high y roll_low terminan en desp+1;      |
//|   close_position usa high/low/close de la PROPIA barra (sin      |
//|   desplazar) y exit_channel_min termina en desp+1.                |
//|                                                                  |
//| EL ESTADO SE CALIENTA: el anillo de anchuras y el in_position /  |
//| bars_in_trade necesitan la historia anterior al arranque         |
//| desplazado del tester, acotada a InpDesde y sin operar.          |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpChanWindow  = 40;                     // chan_window
input double   InpSqueezePct  = 28.26564474622545;       // squeeze_pct
input double   InpClosePosMin = 0.5000206214337989;      // close_pos_min
input int      InpExitWindow  = 27;                      // exit_window
input int      InpMaxHold     = 48;                       // max_hold
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define VENTANA_SQUEEZE 500
#define MIN_SQUEEZE     50

CTesisArnes arnes;

bool   g_en_pos    = false;
int    g_barras    = 0;
bool   g_caliente  = false;

double g_buf_cw[VENTANA_SQUEEZE];
int    g_n_cw   = 0;
int    g_cur_cw = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }
bool MinCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }
bool MaxAltosEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }
bool MinBajosEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//--- Cuantil con interpolacion lineal, igual que pandas .quantile().
double Percentil(double &valores[], const int n, const double q)
  {
   double v[];
   ArrayResize(v, n);
   for(int i = 0; i < n; i++) v[i] = valores[i];
   ArraySort(v);
   double pos = q * (n - 1);
   int lo = (int)MathFloor(pos);
   int hi = (int)MathCeil(pos);
   if(lo < 0) lo = 0;
   if(hi > n - 1) hi = n - 1;
   double frac = pos - lo;
   return(v[lo] + frac * (v[hi] - v[lo]));
  }

//--- Anchura de canal en la barra `p`: (roll_high - roll_low) / close.shift(1),
//--- todo con ventana shift(1) que termina en p+1.
bool ChanWidthEn(const int p, const int n, double &salida)
  {
   double hi = 0.0, lo = 0.0;
   if(!MaxAltosEn(p + 1, n, hi)) return(false);
   if(!MinBajosEn(p + 1, n, lo)) return(false);
   double cierrePrev = iClose(_Symbol, _Period, p + 1);
   if(cierrePrev <= 0.0) return(false);
   salida = (hi - lo) / cierrePrev;
   return(true);
  }

void EmpujarCW(const double v)
  {
   g_buf_cw[g_cur_cw] = v;
   g_cur_cw = (g_cur_cw + 1) % VENTANA_SQUEEZE;
   if(g_n_cw < VENTANA_SQUEEZE) g_n_cw++;
  }

bool UmbralSqueeze(const double squeeze_pct, double &salida)
  {
   if(g_n_cw < MIN_SQUEEZE) return(false);
   double v[];
   ArrayResize(v, g_n_cw);
   for(int k = 0; k < g_n_cw; k++) v[k] = g_buf_cw[k];
   salida = Percentil(v, g_n_cw, squeeze_pct / 100.0);
   return(true);
  }

//+------------------------------------------------------------------+
//| Evalua la barra cerrada `desp`. Entrada CRUDA; salida sale de la |
//| simulacion propia de ruptura corta / max_hold.                   |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double priorMax = 0.0;
   bool hayMax = MaxCierresEn(desp + 1, InpChanWindow, priorMax);

   double width = 0.0;
   bool hayWidth = ChanWidthEn(desp, InpChanWindow, width);

   //--- Umbral ANTES de empujar: la ventana excluye la propia anchura.
   double thresh = 0.0;
   bool hayThresh = UmbralSqueeze(InpSqueezePct, thresh);

   double hi = iHigh(_Symbol, _Period, desp);
   double lo = iLow(_Symbol, _Period, desp);
   double rango = hi - lo;
   bool hayClosePos = (rango > 0.0);
   double closePos = hayClosePos ? (c1 - lo) / rango : 0.0;

   double exitMin = 0.0;
   bool hayExitMin = MinCierresEn(desp + 1, InpExitWindow, exitMin);

   bool breakout    = hayMax && (c1 > priorMax);
   bool wasSqueezed = hayWidth && hayThresh && (width < thresh);
   bool strongClose = hayClosePos && (closePos >= InpClosePosMin);

   entrada = breakout && wasSqueezed && strongClose;    // cruda

   bool exitBreak = hayExitMin && (c1 < exitMin);

   if(g_en_pos)
     {
      g_barras++;
      if(exitBreak || g_barras >= InpMaxHold)
        {
         salida = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
   else
     {
      if(entrada)
        {
         g_en_pos = true;
         g_barras = 0;
        }
     }

   //--- Empuja DESPUES de usar el umbral: shift(1) de chan_width.
   if(hayWidth)
      EmpujarCW(width);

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
   Print("BREA_df8bfd70: calentamiento sobre ", repasadas, " barras previas (anillo squeeze: ",
         g_n_cw, ", en posicion: ", g_en_pos, ")");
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

   //--- Conflicto: 3 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
