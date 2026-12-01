//+------------------------------------------------------------------+
//| TREN_usdjpy_4h_0b4a6512.mq5                                      |
//| Seguimiento de tendencia del dolar-yen: compra la ruptura del    |
//| canal largo de maximos si la media lenta sube, y sale al romper  |
//| el canal corto de minimos o al perder la media rapida.           |
//|                                                                  |
//| LOS DOS CANALES EXCLUYEN LA BARRA QUE DECIDE                     |
//|   `rolling(n).max().shift(1)` y `rolling(n).min().shift(1)`:     |
//|   maximos y minimos (extremos, no cierres) desde la barra 2. El  |
//|   canal de salida mide `max(2, canal_n // 2)` = 12 barras.       |
//|                                                                  |
//| LA PENDIENTE ES LA MEDIA CONTRA ELLA MISMA ma_lento BARRAS ATRAS |
//|   `sma_lento - sma_lento.shift(ma_lento)`: la media de 106       |
//|   barras terminando en la barra 1 menos la que termina en la     |
//|   barra 107. Necesita 212 barras de historia.                    |
//|                                                                  |
//| LAS DOS SENALES SON CRUDAS Y LA SALIDA ES UN `|` DE DOS TERMINOS |
//|   596 entradas y 5.841 salidas para 161 operaciones. En pandas   |
//|   `close < NaN` es False, no NaN, asi que si un canal aun no     |
//|   existe la salida sigue viva por el otro termino.               |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCanalN   = 24;    // canal_n
input int      InpMaLento  = 106;   // ma_lento
input int      InpMaRapido = 14;    // ma_rapido
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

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

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   int canal_salida = (int)MathMax(2, InpCanalN / 2);

   double hi = 0.0, lo = 0.0, sma = 0.0, sma_prev = 0.0, rapida = 0.0;
   bool hay_hi   = MaxAltos(2, InpCanalN, hi);            // shift(1): desde la barra 2
   bool hay_lo   = MinBajos(2, canal_salida, lo);         // idem
   bool hay_sma  = Media(1, InpMaLento, sma);
   bool hay_prev = Media(1 + InpMaLento, InpMaLento, sma_prev);
   bool hay_rap  = Media(1, InpMaRapido, rapida);

   bool entrada = hay_hi && hay_sma && hay_prev
                  && (cierre > hi) && ((sma - sma_prev) > 0.0);

   bool salida = (hay_lo && cierre < lo) || (hay_rap && cierre < rapida);

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
