//+------------------------------------------------------------------+
//| CARR_eurjpy_4h_adce6ecf.mq5                                      |
//| Prima de carry en eurjpy 4h con filtro de volatilidad contenida: |
//| participa en largo mientras la volatilidad realizada esta bajo   |
//| su percentil vol_q de los ultimos vol_lookback valores y el      |
//| precio esta sobre su media; suelta por estres de volatilidad,    |
//| por caer bajo la media o por hold_max barras.                    |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN DEL MISMO BUCLE, LAS DOS GATEADAS         |
//|   El fuente llena entries_arr/exits_arr DENTRO del bucle de      |
//|   in_position/bars_held: solo hay entrada si se estaba plano, y  |
//|   solo hay salida si se estaba abierto. El port replica esa      |
//|   maquina de estados tal cual.                                   |
//|                                                                  |
//| realized_vol ES std(ddof=1) DE log_ret, SIN DESPLAZAR            |
//|   log_ret = ln(close/close.shift(1)); realized_vol =             |
//|   log_ret.rolling(vol_n).std(): la ventana termina en la propia  |
//|   barra que decide (desp), incluye su propio retorno.            |
//|                                                                  |
//| EL UMBRAL ES UN PERCENTIL CON INTERPOLACION LINEAL, DESPLAZADO    |
//|   vol_threshold = realized_vol.shift(1).rolling(vol_lookback)     |
//|   .quantile(vol_q), SIN min_periods explicito => exige la        |
//|   VENTANA COMPLETA (vol_lookback valores). El port mantiene un    |
//|   anillo de las ultimas vol_lookback volatilidades YA VISTAS y lo |
//|   usa ANTES de empujar la de esta barra, para que la ventana     |
//|   excluya la propia volatilidad de la barra que decide (shift(1)).|
//|                                                                  |
//| sma ES SIN DESPLAZAR, TERMINA EN LA PROPIA BARRA.                 |
//|                                                                  |
//| EL ESTADO SE CALIENTA: el anillo de volatilidades y el            |
//| in_position/bars_held necesitan la historia anterior al arranque |
//| desplazado del tester, acotada a InpDesde y sin operar.          |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//| (n_entradas=613, n_salidas=612: la ultima operacion queda abierta |
//| al corte del periodo, igual que en otros ports de esta familia.) |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpVolN       = 22;                     // vol_n
input int      InpVolLookback= 74;                     // vol_lookback
input double   InpVolQ       = 0.6719150107103639;     // vol_q
input int      InpSmaN       = 20;                     // sma_n
input int      InpHoldMax    = 137;                    // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_VOL_LOOKBACK 512

CTesisArnes arnes;

bool   g_en_pos    = false;
int    g_barras    = 0;
bool   g_caliente  = false;

double g_buf_vol[MAX_VOL_LOOKBACK];
int    g_n_vol   = 0;
int    g_cur_vol = 0;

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

//--- std muestral (ddof=1) de los `n` log-retornos que terminan en la
//--- propia barra `desp` (SIN desplazar).
bool RealizedVolEn(const int desp, const int n, double &salida)
  {
   if(n < 2) return(false);
   double lr[];
   ArrayResize(lr, n);
   for(int k = 0; k < n; k++)
     {
      double a = iClose(_Symbol, _Period, desp + k);
      double b = iClose(_Symbol, _Period, desp + k + 1);
      if(a <= 0.0 || b <= 0.0) return(false);
      lr[k] = MathLog(a / b);
     }
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += lr[k];
   double media = suma / n;
   double sq = 0.0;
   for(int k = 0; k < n; k++) sq += (lr[k] - media) * (lr[k] - media);
   salida = MathSqrt(sq / (n - 1));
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

int CapLookback(void) { return(MathMin(InpVolLookback, MAX_VOL_LOOKBACK)); }

void EmpujarVol(const double v)
  {
   int cap = CapLookback();
   if(cap < 1) return;
   g_buf_vol[g_cur_vol % cap] = v;
   g_cur_vol++;
   if(g_n_vol < cap) g_n_vol++;
  }

//--- min_periods implicito = ventana completa (sin argumento explicito
//--- en el fuente, pandas exige vol_lookback observaciones).
bool UmbralVol(double &salida)
  {
   int cap = CapLookback();
   if(cap < 1 || g_n_vol < cap) return(false);
   double v[];
   ArrayResize(v, g_n_vol);
   for(int k = 0; k < g_n_vol; k++) v[k] = g_buf_vol[k];
   salida = Percentil(v, g_n_vol, InpVolQ);
   return(true);
  }

//+------------------------------------------------------------------+
//| Evalua la barra cerrada `desp` y avanza la maquina de estados    |
//| del fuente: entrada y salida salen GATEADAS por la posicion.     |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double rv = 0.0;
   bool hayRv = RealizedVolEn(desp, InpVolN, rv);

   //--- Umbral ANTES de empujar: la ventana excluye la propia volatilidad.
   double thresh = 0.0;
   bool hayThresh = UmbralVol(thresh);

   double sma = 0.0;
   bool haySma = MediaCierresEn(desp, InpSmaN, sma);

   bool lowVol   = hayRv && hayThresh && (rv < thresh);
   bool highVol  = hayRv && hayThresh && (rv > thresh);
   bool aboveSma = haySma && (c1 > sma);
   bool belowSma = haySma && (c1 < sma);

   if(!g_en_pos)
     {
      if(lowVol && aboveSma)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if(highVol || belowSma || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }

   //--- Empuja DESPUES de usar el umbral: shift(1) de realized_vol.
   if(hayRv)
      EmpujarVol(rv);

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
   Print("CARR_adce6ecf: calentamiento sobre ", repasadas, " barras previas (anillo vol: ",
         g_n_vol, ", en posicion: ", g_en_pos, ")");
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
