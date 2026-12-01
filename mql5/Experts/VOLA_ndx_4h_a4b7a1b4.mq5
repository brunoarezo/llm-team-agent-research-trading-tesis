//+------------------------------------------------------------------+
//| VOLA_ndx_4h_a4b7a1b4.mq5                                         |
//| Compra tras un cierre de capitulacion: rango muy grande, cierre  |
//| en la parte baja y vela bajista.                                 |
//|                                                                  |
//| AQUI LAS ENTRADAS *SI* SE FILTRAN POR POSICION                   |
//|   A diferencia de casi todas las demas, el bucle del fuente      |
//|   MUTA la serie de entradas: `entries.iloc[i] = False` en cada   |
//|   barra en que hay posicion, incluida la de salida. Asi que la   |
//|   serie devuelta ya viene filtrada y no hay conflicto posible.   |
//|                                                                  |
//| EL NIVEL DE SALIDA ES EL *MAXIMO* DE LA BARRA DE ENTRADA         |
//|   `signal_high = high.iloc[i]`, no su cierre. Se sale cuando el  |
//|   cierre supera ese maximo o se agota el plazo.                  |
//|                                                                  |
//| EL RANGO SE COMPARA CON SU MEDIANA, no con su media.             |
//|                                                                  |
//| UN RANGO NULO INVALIDA LA BARRA: `bar_range.replace(0, nan)`.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNRange    = 34;                // n_range
input double   InpRangeMult = 2.10078506368951;  // range_mult
input double   InpClosePos  = 0.192191000408318; // close_pos
input int      InpHoldMax   = 15;                // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

double g_rangos[];
int    g_nr = 0;

bool   dentro = false;
int    barras = 0;
double pico   = 0.0;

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

   double cierre = iClose(_Symbol, _Period, 1);
   double abre   = iOpen(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double rango = alto - bajo;
   Empujar(g_rangos, g_nr, InpNRange, rango);

   bool capitulacion = false;
   if(g_nr >= InpNRange && rango > 0.0)
     {
      double mediana = MedianaDe(g_rangos, g_nr);
      if(mediana > 0.0)
        {
         double posicion = (cierre - bajo) / rango;
         if(rango / mediana > InpRangeMult && posicion < InpClosePos
            && (cierre - abre) < 0.0)
            capitulacion = true;
        }
     }

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      if(cierre > pico || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; pico = 0.0; }
      //--- En posicion, la senal de entrada se descarta. Ver la cabecera.
     }
   else
     {
      if(capitulacion)
        {
         entrada = true; dentro = true; barras = 0;
         pico = alto;             // el MAXIMO de la barra, no su cierre
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
