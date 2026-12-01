//+------------------------------------------------------------------+
//| MEAN_ndx_4h_6c0c90e3.mq5                                         |
//| Compra del retroceso a la media de regimen en el Nasdaq con      |
//| filtro de tendencia estructural.                                 |
//|                                                                  |
//| EL FILTRO DE "PRIMER CRUCE" MIRA TRES BARRAS, CADA UNA CONTRA SU |
//| PROPIA BANDA                                                     |
//|   `close.shift(i) >= banda.shift(i)` para i en 1..3, unidos por  |
//|   OR. Los DOS terminos van desplazados: se compara el cierre de  |
//|   hace i barras contra la banda DE ENTONCES, no contra la de     |
//|   ahora. Comparar las tres contra la banda actual es el error    |
//|   natural y cambia el filtro en cuanto la banda se mueve.        |
//|                                                                  |
//|   Su proposito es captar el PRIMER cruce hacia abajo y no un     |
//|   precio ya deprimido desde hace tiempo.                         |
//|                                                                  |
//| LA ESTABILIZACION COMPARA CON EL MINIMO ANTERIOR                 |
//|   `close > low.shift(1)`: el cierre de hoy por encima del minimo |
//|   de AYER. No es el minimo de hoy ni el cierre de ayer.          |
//|                                                                  |
//| LA BANDA USA ATR, no la desviacion de precios ni la de retornos: |
//| es la tercera formula distinta entre las cinco de esta familia.  |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: el fuente usa if/else.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNLargo  = 173;                // n_largo
input int      InpNCorto  = 45;                 // n_corto
input double   InpK       = 0.7893382784754722; // k
input int      InpAtrN    = 5;                  // atr_n
input int      InpHoldMax = 38;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE terminando en la barra `desp`.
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

//--- Banda de la barra `desp`: media corta menos k veces el ATR de ESA barra.
bool Banda(const int desp, double &salida)
  {
   double corto = 0.0, atr = 0.0;
   if(!Media(desp, InpNCorto, corto) || !AtrSimple(desp, InpAtrN, atr))
      return(false);
   salida = corto - InpK * atr;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double corto = 0.0, largo = 0.0, banda = 0.0;
   bool hay_corto = Media(1, InpNCorto, corto);
   bool hay_largo = Media(1, InpNLargo, largo);
   bool hay_banda = Banda(1, banda);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(hay_largo && hay_banda && cierre > largo && cierre < banda)
        {
         //--- Cada barra previa contra SU PROPIA banda. Ver la cabecera.
         bool encima = false;
         for(int s = 1; s <= 3; s++)
           {
            double cs = iClose(_Symbol, _Period, 1 + s);
            double bs = 0.0;
            if(cs > 0.0 && Banda(1 + s, bs) && cs >= bs)
               encima = true;
           }
         double min_previo = iLow(_Symbol, _Period, 2);
         if(encima && min_previo > 0.0 && cierre > min_previo)
           { entrada = true; dentro = true; barras = 0; }
        }
     }
   else
     {
      barras++;
      if((hay_corto && cierre > corto) || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
