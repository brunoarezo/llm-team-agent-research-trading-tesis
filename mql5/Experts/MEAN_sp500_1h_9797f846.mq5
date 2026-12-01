//+------------------------------------------------------------------+
//| MEAN_sp500_1h_9797f846.mq5                                       |
//| Port de "Compra de la caida de la sesion asiatica en el S&P 500  |
//| por transferencia de riesgo al horario de EE.UU. en 1h".         |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL CIERRE DE EE.UU. ES UN ffill DEL CIERRE DE LAS 20h UTC        |
//|   `close.where(hour == 20).ffill()`: el cierre de la barra mas   |
//|   reciente, la actual incluida, cuya hora es 20. Se camina hacia |
//|   atras desde la barra 1 hasta encontrarla. Antes de la primera  |
//|   barra de las 20h de la serie es NaN y no hay entrada.          |
//|                                                                  |
//| LA ENTRADA SOLO SE EVALUA A LAS 12h (una antes de la apertura)   |
//|   `pre_open_hour = (13 - 1) % 24`. Las dos horas son constantes  |
//|   del fuente, no parametros.                                     |
//|                                                                  |
//| LA SALIDA SE CALCULA POR ENTRADA, NO POR ESTADO                  |
//|   Para cada entrada el fuente marca la salida en la primera de   |
//|   las hold_bars barras siguientes con `close < stop`, o en la    |
//|   barra hold_bars si ninguna lo hace. `stop = entry_close -      |
//|   stop_atr * atr_entrada`, congelado al entrar.                  |
//|   Como hay a lo sumo una barra de las 12h por dia y hold_bars=6, |
//|   dos entradas nunca se solapan y una maquina de estados simple  |
//|   es equivalente. Si una entrada cruda cayera con seguimiento    |
//|   abierto, el port reinicia el seguimiento (el fuente marcaria   |
//|   las dos salidas): no ocurre con estos parametros.              |
//|                                                                  |
//| ENTRADAS CRUDAS, SIN CONFLICTOS                                  |
//|   Medido: 265 entradas, 265 salidas, 0 conflictos.               |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input double   InpK        = 1.0104450829171558;  // umbral de caida, en ATR (k)
input int      InpAtrN     = 18;                  // ventana del ATR (atr_n)
input int      InpMaRegime = 152;                 // media de regimen (ma_regime)
input int      InpHoldBars = 6;                   // barras de mantenimiento (hold_bars)
input double   InpStopAtr  = 1.9489739551970857;  // stop en ATR (stop_atr)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

// Constantes del fuente.
#define US_OPEN_HOUR_UTC  13
#define US_CLOSE_HOUR_UTC 20
#define MAX_RETROCESO     2000

CTesisArnes arnes;

bool   siguiendo     = false;
int    barras_dentro = 0;
double nivel_stop    = 0.0;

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

//--- ATR de media SIMPLE de `n` true ranges terminando en `desp`.
bool MediaTr(const int desp, const int n, double &salida)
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

//+------------------------------------------------------------------+
//| `close.where(hour == 20).ffill()` en la barra 1.                 |
//+------------------------------------------------------------------+
bool UltimoCierreUs(double &salida)
  {
   for(int s = 1; s < MAX_RETROCESO; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0) return(false);
      MqlDateTime d;
      TimeToStruct(t, d);
      if(d.hour == US_CLOSE_HOUR_UTC)
        {
         salida = iClose(_Symbol, _Period, s);
         return(salida != 0.0);
        }
     }
   return(false);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   if(t == 0 || cierre == 0.0)
      return;

   MqlDateTime d;
   TimeToStruct(t, d);
   int pre_open_hour = (US_OPEN_HOUR_UTC - 1) % 24;

   // --- salida: la maquina de estados de la entrada en curso ------------
   bool salida = false;
   if(siguiendo)
     {
      barras_dentro++;                     // j = pos + barras_dentro
      bool por_stop   = cierre < nivel_stop;
      bool por_tiempo = barras_dentro >= InpHoldBars;
      if(por_stop || por_tiempo)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }

   // --- entrada cruda: solo a las 12h -----------------------------------
   bool entrada = false;
   if(d.hour == pre_open_hour)
     {
      double atr, sma, cierre_us;
      bool hay_atr = MediaTr(1, InpAtrN, atr);
      bool hay_sma = MediaCierres(1, InpMaRegime, sma);
      bool hay_us  = UltimoCierreUs(cierre_us);
      if(hay_atr && hay_sma && hay_us)
        {
         double gap = cierre - cierre_us;
         if(gap < -InpK * atr && cierre > sma)
           {
            entrada = true;
            siguiendo = true;
            barras_dentro = 0;
            nivel_stop = cierre - InpStopAtr * atr;   // congelado al entrar
           }
        }
     }

   //--- Conflicto: 0 barras medidas. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
