//+------------------------------------------------------------------+
//| VOLA_sp500_30min_78a9f14d.mq5                                    |
//| Venta de prima de volatilidad realizada en el S&P 500: compra     |
//| tras una barra de expansion bajista que ocurre justo despues de  |
//| un tramo en compresion. Salida por recuperar el maximo de la      |
//| barra de entrada o por plazo.                                     |
//|                                                                  |
//| LA COMPRESION SE MIDE EN LA BARRA DE AYER, LA EXPANSION EN LA DE  |
//| HOY                                                               |
//|   `señal_bruta = en_compresion.shift(1) & expansion_bajista`:     |
//|   `en_compresion` (mediana de n_comp < cuantil de n_ref, ambas    |
//|   ventanas incluyendo su propia barra) se evalua en la barra 2;  |
//|   `expansion_bajista` se evalua en la barra 1.                    |
//|                                                                  |
//| EL CUANTIL ES LA INTERPOLACION LINEAL DE PANDAS                   |
//|   `rolling(n_ref).quantile(pct_bajo/100)`: posicion flotante      |
//|   q*(n-1) sobre la serie ordenada, con interpolacion entre los    |
//|   dos vecinos.                                                    |
//|                                                                  |
//| MAQUINA DE ESTADOS if/else: entra si no hay posicion y hay señal  |
//| bruta; sale si el cierre supera el high de la barra de entrada o  |
//| por hold_max. 0 conflictos.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNComp   = 6;                      // n_comp
input int      InpNRef    = 66;                     // n_ref
input double   InpPctBajo = 18.199270520872034;     // pct_bajo
input double   InpMult    = 2.3385301920018895;     // mult
input int      InpHoldMax = 13;                      // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   en_posicion  = false;
int    barras       = 0;
double high_entrada  = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- rango_rel = (high-low)/close de `n` barras terminando en `desp`.
bool RangoRelVentana(const int desp, const int n, double &salida[])
  {
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desp, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   ArrayResize(salida, n);
   for(int k = 0; k < n; k++)
     {
      if(c[k] <= 0.0) return(false);
      salida[k] = (h[k] - l[k]) / c[k];
     }
   return(true);
  }

bool RangoRel(const int desp, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);
   salida = (h - l) / c;
   return(true);
  }

double MedianaDe(const double &v[], const int n)
  {
   double s[];
   ArrayResize(s, n);
   ArrayCopy(s, v, 0, 0, n);
   ArraySort(s);
   int m = n / 2;
   return((n % 2 == 1) ? s[m] : 0.5 * (s[m - 1] + s[m]));
  }

//--- Cuantil con la interpolacion lineal de pandas.
double CuantilDe(const double &v[], const int n, const double q)
  {
   double s[];
   ArrayResize(s, n);
   ArrayCopy(s, v, 0, 0, n);
   ArraySort(s);
   double pos = q * (n - 1);
   int lo = (int)MathFloor(pos);
   int hi = (int)MathCeil(pos);
   return(s[lo] + (s[hi] - s[lo]) * (pos - lo));
  }

bool MedianaComp(const int desp, double &salida)
  {
   double v[];
   if(!RangoRelVentana(desp, InpNComp, v)) return(false);
   salida = MedianaDe(v, InpNComp);
   return(true);
  }

bool UmbralCompresion(const int desp, double &salida)
  {
   double v[];
   if(!RangoRelVentana(desp, InpNRef, v)) return(false);
   salida = CuantilDe(v, InpNRef, InpPctBajo / 100.0);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double o1 = iOpen(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double rr1 = 0.0, mc1 = 0.0, mc2 = 0.0, um2 = 0.0;
   bool hay_rr1 = RangoRel(1, rr1);
   bool hay_mc1 = MedianaComp(1, mc1);
   bool hay_mc2 = MedianaComp(2, mc2);
   bool hay_um2 = UmbralCompresion(2, um2);

   bool en_compresion_ayer = hay_mc2 && hay_um2 && (mc2 < um2);
   bool expansion_bajista_hoy = hay_rr1 && hay_mc1 && (rr1 > InpMult * mc1) && (c1 < o1);

   bool señal_bruta = en_compresion_ayer && expansion_bajista_hoy;

   bool entrada = false, salida = false;

   if(!en_posicion)
     {
      if(señal_bruta)
        { entrada = true; en_posicion = true; barras = 0; high_entrada = h1; }
     }
   else
     {
      barras++;
      bool supera_high = (c1 > high_entrada);
      bool timeout = (barras >= InpHoldMax);
      if(supera_high || timeout)
        { salida = true; en_posicion = false; barras = 0; high_entrada = 0.0; }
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
