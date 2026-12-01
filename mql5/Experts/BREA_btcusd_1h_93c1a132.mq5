//+------------------------------------------------------------------+
//| BREA_btcusd_1h_93c1a132.mq5                                      |
//| Continuacion de ruptura de maximos de N barras en btcusd 1h con  |
//| filtro de expansion de tics y de tendencia; suelta por trailing  |
//| de cierre o por hold_max barras.                                  |
//|                                                                  |
//| LA TENDENCIA NO ESTA DESPLAZADA, EL RESTO SI                     |
//|   don_high_prev, don_low_exit_prev y vol_media_prev llevan       |
//|   shift(1) (ventana que termina en desp+1); tendencia es         |
//|   close.rolling(vent_tend).mean() SIN shift, ventana que         |
//|   termina en la propia barra que decide (desp).                  |
//|                                                                  |
//| LA ENTRADA DEVUELTA ES CRUDA, LA SALIDA SALE DE UNA SIMULACION   |
//|   El fuente devuelve el "entries" vectorizado sin filtrar por    |
//|   estado; solo el bucle que calcula "exits" lleva in_pos y       |
//|   bars_in_pos. El port replica exactamente esa separacion: la    |
//|   entrada que llega a la guarda es la cruda, y bars_in_pos es    |
//|   estado propio del port (no el Abierto() del arnes).            |
//|                                                                  |
//| EL VOLUMEN ES DE TICS (CopyTickVolume), como en los ports BREA_. |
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

input int      InpVentDon  = 32;                   // vent_don
input double   InpMultVol  = 2.01988372177664;     // mult_vol
input int      InpVentVol  = 42;                   // vent_vol
input int      InpVentTend = 128;                  // vent_tend
input int      InpHoldMax  = 139;                  // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo/minimo de n cierres terminando en `desp`.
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

//--- Media de `n` cierres terminando en `desp` (incluye `desp` si desp<=desp).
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

//--- Media de `n` volumenes de tics terminando en `desp`.
bool MediaVolumenEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//+------------------------------------------------------------------+
//| Evalua la barra cerrada `desp`. Entrada CRUDA; salida sale de la |
//| simulacion de trailing/hold que el fuente corre en su bucle.     |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double donHigh = 0.0;
   bool hayDon = MaxCierresEn(desp + 1, InpVentDon, donHigh);

   int effExit = MathMax((int)(InpVentDon / 2), 2);
   double donLowExit = 0.0;
   bool hayExit = MinCierresEn(desp + 1, effExit, donLowExit);

   double volAvg = 0.0;
   bool hayVolAvg = MediaVolumenEn(desp + 1, InpVentVol, volAvg);

   double tendencia = 0.0;
   bool hayTend = MediaCierresEn(desp, InpVentTend, tendencia);

   long vol1arr[];
   bool hayVol1 = (CopyTickVolume(_Symbol, _Period, desp, 1, vol1arr) == 1);
   double vol1 = hayVol1 ? (double)vol1arr[0] : 0.0;

   bool ruptura    = hayDon && (c1 > donHigh);
   bool expansion  = hayVolAvg && hayVol1 && (vol1 > InpMultVol * volAvg);
   bool sobreTend  = hayTend && (c1 > tendencia);

   bool entrada_cruda = ruptura && expansion && sobreTend;
   entrada = entrada_cruda;    // cruda: la devuelve el fuente sin filtrar

   //--- Simulacion de trailing/hold, estado propio del port.
   if(g_en_pos)
     {
      g_barras++;
      bool trailing = hayExit && (c1 < donLowExit);
      if(trailing || g_barras >= InpHoldMax)
        {
         salida = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
   else
     {
      if(entrada_cruda)
        {
         g_en_pos = true;
         g_barras = 0;
        }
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
   Print("BREA_93c1a132: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ", barras ", g_barras, ")");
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
