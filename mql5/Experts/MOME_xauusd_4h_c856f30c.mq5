//+------------------------------------------------------------------+
//| MOME_xauusd_4h_c856f30c.mq5                                      |
//| Momentum de dos velas en el oro filtrado por posicion dentro del |
//| rango de medio plazo.                                            |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 139 VECES                    |
//|   Es la que mas conflictos tiene de las 108. Entradas y salidas  |
//|   son las dos CRUDAS —`close < exit_ma` se emite siempre— asi    |
//|   que coinciden a menudo. `from_signals` se llama sin            |
//|   `conflict_mode` y en esas barras el motor NO abre ni cierra.   |
//|                                                                  |
//|   Sin la guarda, 139 divergencias sobre unas 1.500 operaciones:  |
//|   no habria pasado la puerta y el diagnostico habria apuntado a  |
//|   la logica, que es donde no esta.                               |
//|                                                                  |
//| EL MOMENTUM ES DE DOS BARRAS, NORMALIZADO POR ATR                |
//|   `(close - close.shift(2)) / atr > thresh_atr`. Dos barras, no  |
//|   una ni tres, y dividido por el ATR de la barra actual.         |
//|                                                                  |
//| EL RANGO DE REFERENCIA EXCLUYE LA BARRA ACTUAL                   |
//|   `high.shift(1).rolling(lookback_n).max()`: la posicion dentro  |
//|   del rango se mide contra un canal que NO incluye la barra que  |
//|   decide. Incluirla haria que una barra de ruptura se comparara  |
//|   consigo misma y la posicion saldria siempre cerca de 1.        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpThreshAtr = 0.4969792321574832; // thresh_atr
input int      InpAtrN      = 14;                 // atr_n
input double   InpRangePct  = 0.5815662488327396; // range_pct
input int      InpLookbackN = 97;                 // lookback_n
input int      InpExitMa    = 26;                 // exit_ma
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

//--- Lunes de la semana de `t`, como marca de tiempo. El 1 de enero de 1970
//--- fue jueves, de ahi el +3 para que la semana empiece en lunes.
datetime LunesDe(const datetime t)
  {
   long dias = (long)t / 86400;
   long semana = (dias + 3) / 7;
   return((datetime)((semana * 7 - 3) * 86400));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   double c3 = iClose(_Symbol, _Period, 3);
   if(c1 <= 0.0 || c2 <= 0.0 || c3 <= 0.0)
      return;

   double atr = 0.0, media = 0.0;
   bool hay_atr = AtrSimple(1, InpAtrN, atr);
   bool hay_ma  = Media(1, InpExitMa, media);

   //--- El canal EXCLUYE la barra que decide: empieza en la 2.
   double altos[], bajos[];
   bool hay_canal = (CopyHigh(_Symbol, _Period, 2, InpLookbackN, altos) == InpLookbackN)
                    && (CopyLow(_Symbol, _Period, 2, InpLookbackN, bajos) == InpLookbackN);

   bool entrada = false;
   if(hay_atr && hay_canal && atr > 0.0)
     {
      double hi = altos[ArrayMaximum(altos)];
      double lo = bajos[ArrayMinimum(bajos)];
      double ancho = hi - lo;
      if(ancho > 0.0)
        {
         double pos = (c1 - lo) / ancho;
         double mom = (c1 - c3) / atr;
         if(c1 > c2 && c2 > c3 && mom > InpThreshAtr && pos > InpRangePct)
            entrada = true;
        }
     }

   bool salida = hay_ma && (c1 < media);

   //--- Conflicto: 139 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
