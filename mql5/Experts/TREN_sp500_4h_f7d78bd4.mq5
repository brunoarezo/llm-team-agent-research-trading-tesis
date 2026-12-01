//+------------------------------------------------------------------+
//| TREN_sp500_4h_f7d78bd4.mq5                                       |
//| Retroceso en tendencia del S&P 500: compra cuando el cierre esta |
//| sobre la media lenta, bajo la rapida y por debajo del minimo de  |
//| la barra anterior; sale al recuperar el maximo reciente, al      |
//| perder la media lenta o por tiempo.                              |
//|                                                                  |
//| SIN MEDIAS NO PASA NADA, NI SIQUIERA CUENTA EL PLAZO             |
//|   `if isnan(sma_slow) or isnan(sma_fast): continue`: la barra    |
//|   se salta entera. Solo puede ocurrir en el calentamiento, antes |
//|   de cualquier entrada, asi que el contador nunca se ve afectado.|
//|                                                                  |
//| EL MAXIMO DE SALIDA EXCLUYE LA BARRA QUE DECIDE                  |
//|   `high.shift(1).rolling(n_exit).max()`: n_exit maximos desde la |
//|   barra 2, recalculado en cada barra (no se congela). Si aun no  |
//|   existe, esa condicion de salida esta apagada y quedan las      |
//|   otras dos.                                                     |
//|                                                                  |
//| LA CONFIRMACION ES CONTRA EL MINIMO DE LA BARRA ANTERIOR         |
//|   `close < low.shift(1)`: el minimo de la barra 2, no el de la   |
//|   que decide.                                                    |
//|                                                                  |
//| LAS ENTRADAS SON LAS DE LA MAQUINA DE ESTADOS: con `else`, la    |
//| barra que sale no vuelve a entrar. El plazo se cuenta ANTES de   |
//| comprobarlo: la barra siguiente a la entrada vale 1.             |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNSlow   = 127;   // n_slow
input int      InpNFast   = 12;    // n_fast
input int      InpNExit   = 41;    // n_exit
input int      InpMaxBars = 17;    // max_bars
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre     = iClose(_Symbol, _Period, 1);
   double minimo_ant = iLow(_Symbol, _Period, 2);      // low.shift(1)
   if(cierre <= 0.0)
      return;

   double sma_slow = 0.0, sma_fast = 0.0, max_salida = 0.0;
   bool hay_slow = Media(1, InpNSlow, sma_slow);
   bool hay_fast = Media(1, InpNFast, sma_fast);
   if(!hay_slow || !hay_fast)
      return;                                          // `continue` del fuente

   bool hay_max = MaxAltos(2, InpNExit, max_salida);   // shift(1): desde la barra 2

   bool entrada = false;
   bool salida  = false;
   if(dentro)
     {
      barras++;
      bool recupera = hay_max && (cierre > max_salida);
      bool tiempo   = barras >= InpMaxBars;
      bool tendencia_rota = (cierre < sma_slow);
      if(recupera || tiempo || tendencia_rota)
        { salida = true; dentro = false; barras = 0; }
     }
   else
     {
      bool cond_trend    = (cierre > sma_slow);
      bool cond_pullback = (cierre < sma_fast);
      bool cond_confirm  = (minimo_ant > 0.0) && (cierre < minimo_ant);
      if(cond_trend && cond_pullback && cond_confirm)
        { entrada = true; dentro = true; barras = 0; }
     }

   //--- Conflicto: 0 barras segun el .md (el `else` lo impide).
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
