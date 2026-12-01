//+------------------------------------------------------------------+
//| TREN_xauusd_4h_98b1a088.mq5                                      |
//| Continuacion de la tendencia del oro tras contraccion de         |
//| volatilidad: ruptura del maximo previo con la volatilidad en un  |
//| percentil bajo de sus ultimas 250 barras; chandelier de ATR.     |
//|                                                                  |
//| EL ATR ES ewm(alpha=1/14, adjust=False): LA RECURSION SI         |
//|   Es el unico de la familia con `adjust=False`, o sea la         |
//|   recursion y = (1-a)*y + a*tr que arranca en y0 = tr0 = H0-L0   |
//|   de la PRIMERA barra de la serie. No es el EwmMedia del include |
//|   (que es adjust=True) ni el iATR (Wilder con media inicial).    |
//|   Depende de toda la historia, asi que se reconstruye desde la   |
//|   primera barra en cada tick; con min_periods=14 vale desde la   |
//|   barra 14 de la serie.                                          |
//|                                                                  |
//| EL RANGO PERCENTIL ES SOBRE 250 BARRAS COMPLETAS Y CUENTA <=     |
//|   `vol.rolling(250).apply(lambda x: (x <= x[-1]).sum()/len(x)   |
//|   *100)`: min_periods por defecto = 250, asi que exige 250       |
//|   volatilidades validas. Cuenta la propia barra (<=), asi que el |
//|   minimo posible es 0.4, no 0. `vol` es std con ddof=1 de los    |
//|   retornos simples (`pct_change`), no logaritmicos.              |
//|                                                                  |
//| EL DISPARO ES CONTRA EL MAXIMO DE CIERRES PREVIO                 |
//|   `close.rolling(comp_bars).max().shift(1)`: cierres, no highs,  |
//|   leidos desde la barra 2.                                       |
//|                                                                  |
//| ENTRADAS FILTRADAS POR ESTADO (if/else): 0 conflictos. En la     |
//| barra de entrada no se evalua la salida. El maximo se actualiza  |
//| antes del trailing.                                              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaLento    = 47;                 // ma_lento
input int      InpPendienteN = 17;                 // pendiente_n
input int      InpCompBars   = 13;                 // comp_bars
input double   InpCompPct    = 35.55971522500803;  // comp_pct
input double   InpChandAtr   = 3.0746542834915;    // chand_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define VENTANA_PCT 250
#define ATR_ALPHA   (1.0 / 14.0)
#define ATR_MINP    14

CTesisArnes arnes;

bool   dentro = false;
double maximo = 0.0;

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

bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- Rango percentil (0..100) de la volatilidad de la barra 1 dentro de
//--- las ultimas VENTANA_PCT volatilidades, todas validas.
bool RangoPercentil(double &salida)
  {
   int total = VENTANA_PCT + InpCompBars;   // cierres: 250 vol x comp_bars retornos
   double c[];
   if(CopyClose(_Symbol, _Period, 1, total, c) != total) return(false);

   double ret[];
   ArrayResize(ret, total);
   ret[0] = 0.0;
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0) return(false);
      ret[k] = c[k] / c[k - 1] - 1.0;
     }

   double vol[];
   ArrayResize(vol, VENTANA_PCT);
   for(int j = 0; j < VENTANA_PCT; j++)
     {
      //--- retornos ret[j+1 .. j+comp_bars]
      double m = 0.0;
      for(int q = j + 1; q <= j + InpCompBars; q++) m += ret[q];
      m /= InpCompBars;
      double s2 = 0.0;
      for(int q = j + 1; q <= j + InpCompBars; q++)
        { double d = ret[q] - m; s2 += d * d; }
      vol[j] = MathSqrt(s2 / (InpCompBars - 1));
     }

   double ultima = vol[VENTANA_PCT - 1];
   int cuenta = 0;
   for(int j = 0; j < VENTANA_PCT; j++)
      if(vol[j] <= ultima) cuenta++;
   salida = (double)cuenta / VENTANA_PCT * 100.0;
   return(true);
  }

//--- ATR ewm(alpha=1/14, adjust=False) reconstruido desde la primera barra
//--- de la serie hasta la barra 1. Ver la cabecera.
bool AtrEwmRecursivo(double &salida)
  {
   int total = Bars(_Symbol, _Period) - 1;   // barras 1..total, sin la 0
   if(total < ATR_MINP) return(false);
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, 1, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, 1, total, c) != total) return(false);

   double y = h[0] - l[0];
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      double tr = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
      y = (1.0 - ATR_ALPHA) * y + ATR_ALPHA * tr;
     }
   salida = y;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double ma = 0.0, ma_prev = 0.0, pct = 0.0, tope = 0.0, atr = 0.0;
   bool hay_ma   = Media(1, InpMaLento, ma);
   bool hay_prev = Media(1 + InpPendienteN, InpMaLento, ma_prev);
   bool hay_pct  = RangoPercentil(pct);
   bool hay_tope = MaxCierres(2, InpCompBars, tope);
   bool hay_atr  = AtrEwmRecursivo(atr);

   bool regimen    = hay_ma && hay_prev && (c1 > ma) && ((ma - ma_prev) > 0.0);
   bool compresion = hay_pct && (pct < InpCompPct);
   bool disparo    = hay_tope && (c1 > tope);
   bool cruda      = regimen && compresion && disparo;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda)
        { entrada = true; dentro = true; maximo = c1; }
     }
   else
     {
      if(c1 > maximo) maximo = c1;
      bool trailing = hay_atr && (c1 < maximo - InpChandAtr * atr);
      bool ma_stop  = hay_ma && (c1 < ma);
      if(trailing || ma_stop)
        { salida = true; dentro = false; maximo = 0.0; }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
