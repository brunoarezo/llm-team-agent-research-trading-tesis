//+------------------------------------------------------------------+
//| TREN_xauusd_4h_1a7b356b.mq5                                      |
//| Continuacion de tendencia del oro por ruptura de canal con       |
//| filtro de pendiente.                                             |
//|                                                                  |
//| EL CANAL SE HACE CON *CIERRES*, NO CON MAXIMOS NI MINIMOS        |
//|   `close.shift(1).rolling(entry_n).max()`. Es el error mas facil |
//|   de cometer aqui, porque "canal de Donchian" significa maximos  |
//|   y minimos en todos los libros y en la hermana `a7da2a45`.      |
//|                                                                  |
//|   Un canal de cierres es SIEMPRE mas estrecho que uno de         |
//|   extremos, asi que la ruptura dispara antes y mas veces. No da  |
//|   error: da mas operaciones y un resultado distinto.             |
//|                                                                  |
//| LA PENDIENTE SI TIENE DESPLAZAMIENTO DIRECTO                     |
//|   Aqui `slope_lag` es el desplazamiento en barras, no un divisor |
//|   como en `a7da2a45`. Dos estrategias de la misma familia con    |
//|   parametros que se llaman casi igual y significan cosas         |
//|   distintas.                                                     |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS y la salida sale de la maquina de        |
//| estados: el plazo cuenta desde la barra de entrada.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpEntryN   = 72;   // entry_n
input int      InpExitN    = 7;    // exit_n
input int      InpTrendN   = 94;   // trend_n
input int      InpSlopeLag = 16;   // slope_lag (BARRAS)
input int      InpMaxHold  = 95;   // max_hold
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

//--- Maximo y minimo de `n` CIERRES terminando en `desp`. Ver la cabecera:
//--- estas estrategias hacen el canal con cierres, no con extremos.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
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
   if(cierre <= 0.0)
      return;

   //--- Canal de CIERRES desde la barra 2. Ver la cabecera.
   double hi = 0.0, lo = 0.0, ma = 0.0, ma_lag = 0.0;
   bool hay_hi  = MaxCierres(2, InpEntryN, hi);
   bool hay_lo  = MinCierres(2, InpExitN, lo);
   bool hay_ma  = Media(1, InpTrendN, ma);
   bool hay_lag = Media(1 + InpSlopeLag, InpTrendN, ma_lag);

   bool entrada = hay_hi && hay_ma && hay_lag
                  && cierre > hi && (ma - ma_lag) > 0.0;
   bool quiebre = hay_lo && (cierre < lo);

   bool salida = false;
   if(dentro)
     {
      barras++;
      if(quiebre || barras >= InpMaxHold)
        { salida = true; dentro = false; barras = 0; }
     }
   if(!dentro && entrada)
     { dentro = true; barras = 0; }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
