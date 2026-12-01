//+------------------------------------------------------------------+
//| TREN_usdjpy_4h_54ccc69b.mq5                                      |
//| Ruptura de Donchian en el yen con filtro de media larga y de su  |
//| pendiente; salida por media rapida o por minimo de N_exit.       |
//|                                                                  |
//| LOS DOS CANALES EXCLUYEN LA BARRA QUE DECIDE                     |
//|   `high.rolling(N).max().shift(1)` para la entrada y             |
//|   `low.rolling(N_exit).min().shift(1)` para la salida: los dos   |
//|   se leen desde la barra 2, con ventanas DISTINTAS (36 y 39).    |
//|                                                                  |
//| LA PENDIENTE ES UNA DIFERENCIA DE MEDIAS A slope_lookback BARRAS |
//|   `sma_slow - sma_slow.shift(slope_lookback)`: la misma media de |
//|   M cierres, terminando 28 barras antes. No es una regresion.    |
//|                                                                  |
//| ENTRADAS Y SALIDAS CRUDAS, SIN ESTADO                            |
//|   Las dos se emiten en cada barra. Segun el .md hay 0 barras     |
//|   con entrada y salida a la vez; la guarda se deja igual.        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpN             = 36;   // N
input int      InpM             = 148;  // M
input int      InpSlopeLookback = 28;   // slope_lookback
input int      InpK             = 9;    // K
input int      InpNExit         = 39;   // N_exit
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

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

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   //--- Canales desde la barra 2: `.shift(1)` sobre el rolling.
   double dh = 0.0, dl = 0.0, ma_lenta = 0.0, ma_lenta_prev = 0.0, ma_rapida = 0.0;
   bool hay_dh = MaxAltos(2, InpN, dh);
   bool hay_dl = MinBajos(2, InpNExit, dl);
   bool hay_ml = Media(1, InpM, ma_lenta);
   bool hay_mp = Media(1 + InpSlopeLookback, InpM, ma_lenta_prev);
   bool hay_mr = Media(1, InpK, ma_rapida);

   bool entrada = hay_dh && hay_ml && hay_mp
                  && c1 > dh
                  && c1 > ma_lenta
                  && (ma_lenta - ma_lenta_prev) > 0.0;

   //--- `fillna(False)` en cada termino: un NaN no bloquea al otro.
   bool salida = (hay_mr && c1 < ma_rapida) || (hay_dl && c1 < dl);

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
