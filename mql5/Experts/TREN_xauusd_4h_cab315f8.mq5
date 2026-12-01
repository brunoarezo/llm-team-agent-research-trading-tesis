//+------------------------------------------------------------------+
//| TREN_xauusd_4h_cab315f8.mq5                                      |
//| Ruptura de canal de Donchian en el oro con filtro de media y     |
//| salida por trailing de ATR o por cierre bajo la media.           |
//|                                                                  |
//| EL CANAL EXCLUYE LA BARRA QUE DECIDE                             |
//|   `high.rolling(don_n).max().shift(1)`: maximo de HIGHS de las   |
//|   don_n barras previas, leido desde la barra 2.                  |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE (`tr.rolling(atr_n).mean`) |
//|   y la entrada exige ademas que ma y atr sean validos.           |
//|                                                                  |
//| EL MAXIMO SE ACTUALIZA ANTES DEL TRAILING                        |
//|   `highest = max(highest, close)` y despues                      |
//|   `close < highest - trail_atr * atr`. Sin ATR en la barra el    |
//|   nivel es NaN y la comparacion da False (no sale por trailing). |
//|                                                                  |
//| ENTRADAS FILTRADAS POR ESTADO (if/else): 0 conflictos y no se    |
//| evalua la salida en la barra de entrada.                         |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonN     = 38;                  // don_n
input int      InpMaN      = 98;                  // ma_n
input int      InpAtrN     = 14;                  // atr_n
input double   InpTrailAtr = 1.9172511396235141;  // trail_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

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

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- True Range de `n` barras terminando en `desp`, en orden cronologico.
//--- La primera barra de la serie no tiene cierre previo y vale H-L.
bool SerieTR(const int desp, const int n, double &tr[])
  {
   int total = Bars(_Symbol, _Period);
   if(n <= 0 || desp + n > total) return(false);
   bool hay_previo = (desp + n < total);
   int cnt = hay_previo ? n + 1 : n;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, cnt, h) != cnt) return(false);
   if(CopyLow(_Symbol,   _Period, desp, cnt, l) != cnt) return(false);
   if(CopyClose(_Symbol, _Period, desp, cnt, c) != cnt) return(false);
   ArrayResize(tr, n);
   int off = hay_previo ? 1 : 0;
   for(int k = 0; k < n; k++)
     {
      int j = k + off;
      double rango = h[j] - l[j];
      if(j == 0) { tr[k] = rango; continue; }
      double p = c[j - 1];
      tr[k] = MathMax(rango, MathMax(MathAbs(h[j] - p), MathAbs(l[j] - p)));
     }
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrMediaSimple(const int desp, const int n, double &salida)
  {
   double tr[];
   if(!SerieTR(desp, n, tr)) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += tr[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal = 0.0, ma = 0.0, atr = 0.0;
   bool hay_canal = MaxAltos(2, InpDonN, canal);
   bool hay_ma    = Media(1, InpMaN, ma);
   bool hay_atr   = AtrMediaSimple(1, InpAtrN, atr);

   bool cruda = hay_canal && hay_ma && (c1 > canal) && (c1 > ma);

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda && hay_ma && hay_atr)
        { entrada = true; dentro = true; maximo = c1; }
     }
   else
     {
      if(c1 > maximo) maximo = c1;
      bool trailing = hay_atr && (c1 < maximo - InpTrailAtr * atr);
      bool bajo_ma  = hay_ma && (c1 < ma);
      if(trailing || bajo_ma)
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
