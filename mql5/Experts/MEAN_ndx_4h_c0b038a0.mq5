//+------------------------------------------------------------------+
//| MEAN_ndx_4h_c0b038a0.mq5                                         |
//| Port de "Compra de la caida de varios dias del Nasdaq con        |
//| confirmacion de agotamiento de actividad en 4h".                 |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA VOLATILIDAD ES DESVIACION MUESTRAL DE LOS RETORNOS SIMPLES    |
//|   `close.pct_change().rolling(ma_n).std()`: ddof=1 sobre ma_n    |
//|   retornos, que necesitan ma_n+1 cierres. El umbral de caida es  |
//|   `-caida_k * vol_std` y se compara con `close/close.shift(n)-1`.|
//|                                                                  |
//| EL MAXIMO DE TICS INCLUYE LA BARRA QUE DECIDE                    |
//|   `volume.rolling(caida_n).max()` sin shift. `agotamiento` es    |
//|   `volume < max`, asi que solo pasa cuando la barra actual NO es |
//|   la de mayor volumen de la ventana (estricto: si empata, no).   |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS                                         |
//|   `df["volume"]` del parquet es volumen de tics: `iTickVolume`,  |
//|   no `iRealVolume`.                                              |
//|                                                                  |
//| ENTRADAS Y SALIDAS FILTRADAS POR EL ESTADO                       |
//|   `if not en_posicion: ... else: ...`. Medido: 744 entradas, 744 |
//|   salidas, 0 conflictos. Salida por `close > ma` o hold_max.     |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpMaN     = 51;                  // media y ventana de volatilidad (ma_n)
input int      InpCaidaN  = 7;                   // barras de la caida (caida_n)
input double   InpCaidaK  = 1.5346640903139344;  // multiplo de la volatilidad (caida_k)
input int      InpHoldMax = 3;                   // tope de barras en posicion (hold_max)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool siguiendo     = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Desviacion muestral (ddof=1) de `n` retornos simples que terminan
//--- en `desp`. Hacen falta n+1 cierres.
bool StdRetornos(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   double m = 0.0;
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] == 0.0) return(false);
      r[k - 1] = c[k] / c[k - 1] - 1.0;
      m += r[k - 1];
     }
   m /= n;
   double s2 = 0.0;
   for(int j = 0; j < n; j++)
     {
      double dv = r[j] - m;
      s2 += dv * dv;
     }
   salida = MathSqrt(s2 / (n - 1));
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double ma, sd;
   bool hay_ma = MediaCierres(1, InpMaN, ma);
   bool hay_sd = StdRetornos(1, InpMaN, sd);

   double c_previo = iClose(_Symbol, _Period, 1 + InpCaidaN);
   bool hay_ret = c_previo > 0.0;
   double ret_acum = hay_ret ? (cierre / c_previo - 1.0) : 0.0;

   // Maximo de tics de las caida_n barras que TERMINAN en la 1, incluida.
   long v[];
   bool hay_vol = (CopyTickVolume(_Symbol, _Period, 1, InpCaidaN, v) == InpCaidaN);
   double v_max = hay_vol ? (double)v[ArrayMaximum(v)] : 0.0;
   double v_act = (double)iTickVolume(_Symbol, _Period, 1);

   bool senal = hay_ma && (cierre < ma)
                && hay_sd && hay_ret && (ret_acum < -InpCaidaK * sd)
                && hay_vol && (v_act < v_max);

   bool entrada = false, salida = false;

   if(!siguiendo)
     {
      if(senal)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      bool sale_por_ma     = hay_ma && (cierre > ma);
      bool sale_por_tiempo = barras_dentro >= InpHoldMax;
      if(sale_por_ma || sale_por_tiempo)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }

   //--- Conflicto: 0 barras medidas (filtradas por el estado).
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
