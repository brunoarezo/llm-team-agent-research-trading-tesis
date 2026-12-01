//+------------------------------------------------------------------+
//| VOLA_ndx_4h_cb174842.mq5                                         |
//| Compra tras dos cierres de expansion bajista dentro de tendencia |
//| alcista.                                                         |
//|                                                                  |
//| EL ATR VA DESPLAZADO UNA BARRA                                   |
//|   `tr.rolling(atr_n).mean().shift(1)`: la expansion compara el   |
//|   rango verdadero de HOY contra el ATR de AYER. Si se comparara  |
//|   contra el de hoy, la propia barra de expansion inflaria su     |
//|   referencia y la condicion casi nunca se cumpliria.             |
//|                                                                  |
//| DOS CIERRES BAJISTAS SEGUIDOS                                    |
//|   `bearish & bearish.shift(1)`: la barra actual y la anterior,   |
//|   cada una comparada con SU propia previa. Hacen falta tres      |
//|   cierres.                                                       |
//|                                                                  |
//| CUATRO CONDICIONES A LA VEZ: dos cierres bajistas, expansion de  |
//| rango, precio bajo la media rapida y sobre la lenta.             |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: el fuente usa if/else.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN    = 9;                  // atr_n
input double   InpAtrMult = 1.4549922636968469; // atr_mult
input int      InpSmaFast = 20;                 // sma_fast
input int      InpTrendN  = 220;                // trend_n
input int      InpHoldMax = 17;                 // hold_max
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

//--- Rango verdadero de la barra `desp`.
bool RangoVerdadero(const int desp, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   double p = iClose(_Symbol, _Period, desp + 1);
   if(h <= 0.0 || p <= 0.0) return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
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

//--- Empuja `v` en un buffer circular de tamano `maximo`.
void Empujar(double &buf[], int &n, const int maximo, const double v)
  {
   if(n < maximo)
     {
      ArrayResize(buf, n + 1);
      buf[n] = v; n++;
      return;
     }
   for(int k = 1; k < n; k++) buf[k - 1] = buf[k];
   buf[n - 1] = v;
  }

//--- Mediana de un buffer, sin alterarlo.
double MedianaDe(const double &buf[], const int n)
  {
   double v[];
   ArrayResize(v, n);
   ArrayCopy(v, buf, 0, 0, n);
   ArraySort(v);
   int m = n / 2;
   return((n % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]));
  }

//--- Cuantil con la interpolacion lineal de pandas.
double CuantilDe(const double &buf[], const int n, const double q)
  {
   double v[];
   ArrayResize(v, n);
   ArrayCopy(v, buf, 0, 0, n);
   ArraySort(v);
   double pos = q * (n - 1);
   int lo = (int)MathFloor(pos);
   int hi = (int)MathCeil(pos);
   return(v[lo] + (v[hi] - v[lo]) * (pos - lo));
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

   double tr = 0.0, atr = 0.0, rapida = 0.0, tend = 0.0;
   bool hay_tr = RangoVerdadero(1, tr);
   //--- El ATR de la barra 2: el desplazamiento del fuente.
   bool hay_atr = AtrSimple(2, InpAtrN, atr);
   bool hay_rap = Media(1, InpSmaFast, rapida);
   bool hay_ten = Media(1, InpTrendN, tend);

   bool dos_bajistas = (c1 < c2) && (c2 < c3);

   bool setup = hay_tr && hay_atr && hay_rap && hay_ten
                && dos_bajistas
                && tr > atr * InpAtrMult
                && c1 < rapida && c1 > tend;

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(setup)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      bool sube = hay_rap && (c1 > rapida);
      if(sube || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
