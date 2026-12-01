//+------------------------------------------------------------------+
//| MOME_ndx_4h_b0ec7269.mq5                                         |
//| Momentum de continuacion del Nasdaq en 4h: retorno logaritmico   |
//| de mom_n barras por encima de su propia volatilidad, sobre la    |
//| SMA de tendencia y con participacion creciente. Sale al girar el |
//| momentum, al perder la tendencia o por stop en ATR.              |
//|                                                                  |
//| EL UMBRAL DE MOMENTUM ES LA DESVIACION DE mom_n RETORNOS LOG     |
//|   `log_ret.rolling(mom_n).std()` con ddof=1: hacen falta         |
//|   mom_n + 1 cierres, los mismos que para `close.shift(mom_n)`.   |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS Y LAS DOS MEDIAS INCLUYEN LA BARRA      |
//|   `volume.rolling(5).mean() > volume.rolling(mom_n).mean()`. El  |
//|   5 esta fijo en el fuente, igual que el ATR de 20 barras.       |
//|                                                                  |
//| EL STOP USA EL ATR DE LA BARRA ACTUAL, NO EL DE LA ENTRADA       |
//|   `price <= entry_price - atr_mult * atr[i]`: la distancia se    |
//|   recalcula cada barra. `<=`, no `<`.                            |
//|                                                                  |
//| LA SALIDA POR MOMENTUM ES `<= 0`, LA ENTRADA `> 0`               |
//|   `exit = (mom_ret <= 0) | (close < sma_trend)`.                 |
//|                                                                  |
//| if/else: la barra de entrada no sale. Conflictos segun el .md:   |
//|   0. La ultima operacion queda abierta al final (379 vs 378).    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMomN    = 13;                  // mom_n
input double   InpVolMult = 0.7039986481098578;  // vol_mult
input int      InpTrendN  = 80;                  // trend_n
input double   InpAtrMult = 2.573620575962589;   // atr_mult
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

//--- Fijos en el fuente, no son parametros.
#define VOL_RECIENTE_N 5
#define ATR_N          20

CTesisArnes arnes;

bool   dentro         = false;
double precio_entrada = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Retorno log de `n` barras y desviacion ddof=1 de los `n` retornos
//--- log de una barra, ambos terminando en `desp`. n+1 cierres.
bool MomentumYDesv(const int desp, const int n, double &mom, double &desv)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0 || c[k] <= 0.0) return(false);
      r[k - 1] = MathLog(c[k] / c[k - 1]);
     }
   mom = MathLog(c[total - 1] / c[0]);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += r[k];
   double m = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - m) * (r[k] - m);
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

//--- Media del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE de `n` TR terminando en `desp`.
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

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double mom = 0.0, ret_std = 0.0, sma = 0.0, vol_rec = 0.0, vol_base = 0.0, atr = 0.0;
   bool hay_mom  = MomentumYDesv(1, InpMomN, mom, ret_std);
   bool hay_sma  = Media(1, InpTrendN, sma);
   bool hay_vrec = MediaVolumen(1, VOL_RECIENTE_N, vol_rec);
   bool hay_vbas = MediaVolumen(1, InpMomN, vol_base);
   bool hay_atr  = AtrSimple(1, ATR_N, atr);

   //--- Mascaras crudas; NaN de pandas = false.
   bool mom_fuerte    = hay_mom && (mom > 0.0) && (mom > InpVolMult * ret_std);
   bool sobre_tend    = hay_sma && cierre > sma;
   bool participacion = hay_vrec && hay_vbas && vol_rec > vol_base;
   bool entry_cond    = mom_fuerte && sobre_tend && participacion;

   bool exit_cond = (hay_mom && mom <= 0.0) || (hay_sma && cierre < sma);

   bool entrada = false, salida = false;

   if(dentro)
     {
      bool stop_hit = hay_atr && (cierre <= precio_entrada - InpAtrMult * atr);
      if(exit_cond || stop_hit)
        { salida = true; dentro = false; precio_entrada = 0.0; }
     }
   else if(entry_cond)
     { entrada = true; dentro = true; precio_entrada = cierre; }

   //--- Conflicto: 0 barras segun el .md. Guarda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
