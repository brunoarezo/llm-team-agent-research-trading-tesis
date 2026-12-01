//+------------------------------------------------------------------+
//| TREN_ndx_4h_7c476e73.mq5                                         |
//| Compra del retroceso en el Nasdaq dentro de estructura alcista:  |
//| entra cuando el cierre se ha alejado del maximo reciente mas de  |
//| pull_atr ATRs y la barra rebota; sale al recuperar ese maximo,   |
//| al perder la media larga o por tiempo.                           |
//|                                                                  |
//| EL MAXIMO DE REFERENCIA EXCLUYE LA BARRA QUE DECIDE              |
//|   `high.rolling(n_alto).max().shift(1)`: n_alto maximos desde la |
//|   barra 2. Ese mismo valor se CONGELA en la entrada como         |
//|   objetivo (`entry_target`) y la salida es `close >= objetivo`.  |
//|                                                                  |
//| EL DISPARADOR ES BARRA ALCISTA Y CIERRE SOBRE EL ANTERIOR        |
//|   `close > open & close > close.shift(1)`: las dos condiciones.  |
//|                                                                  |
//| LAS ENTRADAS SON LAS DE LA MAQUINA DE ESTADOS                    |
//|   `entries[i]` solo se marca fuera de posicion, y con `else` la  |
//|   barra que sale no vuelve a entrar. El plazo se cuenta ANTES de |
//|   comprobarlo: la barra siguiente a la entrada vale 1.           |
//|                                                                  |
//| ATR == 0 daria pullback infinito: pasa el filtro si el retroceso |
//| es positivo. Se replica por completitud.                         |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaLargo = 177;                 // ma_largo
input int      InpNAlto   = 42;                  // n_alto
input double   InpPullAtr = 3.7014251962572673;  // pull_atr
input int      InpAtrN    = 29;                  // atr_n
input int      InpHoldMax = 55;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro   = false;
int    barras   = 0;
double objetivo = 0.0;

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

//--- ATR de media SIMPLE terminando en `desp`.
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
   double abre   = iOpen(_Symbol, _Period, 1);
   double previo = iClose(_Symbol, _Period, 2);
   if(cierre <= 0.0)
      return;

   double sma = 0.0, atr = 0.0, maximo = 0.0;
   bool hay_sma = Media(1, InpMaLargo, sma);
   bool hay_atr = AtrSimple(1, InpAtrN, atr);
   bool hay_max = MaxAltos(2, InpNAlto, maximo);     // shift(1): desde la barra 2

   bool pullback_ok = false;
   if(hay_max && hay_atr)
     {
      double retroceso = maximo - cierre;
      if(atr > 0.0)
         pullback_ok = (retroceso / atr) >= InpPullAtr;
      else
         pullback_ok = (retroceso > 0.0);           // +inf pasa; -inf y NaN no
     }

   bool cruda = hay_sma && (cierre > sma)
                && pullback_ok
                && (cierre > abre) && (previo > 0.0) && (cierre > previo);
   bool trend_break = hay_sma && (cierre < sma);

   bool entrada = false;
   bool salida  = false;
   if(!dentro)
     {
      if(cruda && hay_max)
        { entrada = true; dentro = true; barras = 0; objetivo = maximo; }
     }
   else
     {
      barras++;
      bool objetivo_ok = (cierre >= objetivo);
      bool time_out    = barras >= InpHoldMax;
      if(objetivo_ok || trend_break || time_out)
        { salida = true; dentro = false; barras = 0; objetivo = 0.0; }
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
