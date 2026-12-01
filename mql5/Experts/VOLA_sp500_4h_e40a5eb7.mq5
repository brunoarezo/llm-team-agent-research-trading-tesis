//+------------------------------------------------------------------+
//| VOLA_sp500_4h_e40a5eb7.mq5                                       |
//| Compra bajo la banda inferior de volatilidad de retornos con la  |
//| tendencia larga a favor en el S&P 500; sale al recuperar la      |
//| media o por tiempo.                                              |
//|                                                                  |
//| LA BANDA MEZCLA PRECIO Y RETORNO                                 |
//|   `lower_band = ma - band_mult * std * close`: `std` es la       |
//|   desviacion MUESTRAL (ddof=1) de los retornos simples           |
//|   (`pct_change`) de las ultimas ma_n barras, y se multiplica por |
//|   el cierre de la barra que decide para volver a puntos. No es   |
//|   una banda de Bollinger sobre precios.                          |
//|                                                                  |
//| LA DESVIACION ARRANCA UNA BARRA DESPUES QUE LA MEDIA             |
//|   El primer retorno es NaN, asi que `ret.rolling(ma_n).std()`   |
//|   necesita ma_n+1 cierres. Antes de eso la banda es NaN y no     |
//|   hay entrada aunque la media ya exista.                         |
//|                                                                  |
//| La salida es `close > ma` o `bars_in_trade >= hold_max`; la      |
//| maquina es if/else y la barra que sale no reentra.               |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaN      = 33;                 // ma_n
input double   InpBandMult = 1.0067207879961821; // band_mult
input int      InpRegimeN  = 146;                // regime_n
input int      InpHoldMax  = 3;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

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

//--- Desviacion MUESTRAL (ddof=1) de los `n` retornos simples que
//--- terminan en `desp`. Necesita n+1 cierres.
bool DesvRetornos(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n + 1, c) != n + 1) return(false);
   double r[];
   ArrayResize(r, n);
   double s = 0.0;
   for(int k = 0; k < n; k++)
     {
      if(c[k] <= 0.0) return(false);
      r[k] = c[k + 1] / c[k] - 1.0;
      s += r[k];
     }
   double media = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - media) * (r[k] - media);
   salida = MathSqrt(sc / (n - 1));
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double ma = 0.0, desv = 0.0, regimen = 0.0;
   bool hay_ma  = Media(1, InpMaN, ma);
   bool hay_sd  = DesvRetornos(1, InpMaN, desv);
   bool hay_reg = Media(1, InpRegimeN, regimen);

   bool sobrevendido = hay_ma && hay_sd && (c1 < ma - InpBandMult * desv * c1);
   bool alcista      = hay_reg && (c1 > regimen);
   bool entrada_cruda = sobrevendido && alcista;

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(entrada_cruda)
        {
         entrada = true;
         dentro  = true;
         barras  = 0;
        }
     }
   else
     {
      barras++;
      bool sobre_ma = hay_ma && (c1 > ma);
      if(sobre_ma || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }

   //--- Conflicto: 0 barras. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
