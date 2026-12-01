//+------------------------------------------------------------------+
//| OVER_xauusd_1h_a145f2c6.mq5                                      |
//| Sobrenoche del oro anclado al cierre americano, con filtro de    |
//| tendencia y stop por ATR.                                        |
//|                                                                  |
//| EL ATR ES DE 14 Y NO ES PARAMETRO                                |
//|   `atr14 = tr.rolling(14)` esta fijo en el fuente, mientras que  |
//|   `sma_n` si se optimiza. Usar `sma_n` tambien para el ATR —el   |
//|   error natural, porque es el unico entero a mano— daria un stop |
//|   calculado sobre 38 barras en vez de 14.                        |
//|                                                                  |
//|   Y es de media SIMPLE del rango verdadero: `iATR` suaviza a la  |
//|   Wilder y no coincide nunca.                                    |
//|                                                                  |
//| EL STOP SE COMPARA CON EL MINIMO, NO CON EL CIERRE               |
//|   `low[i] <= stop_price`. Es la unica de esta tanda que mira el  |
//|   minimo: las otras tres usan el cierre. Con el cierre el stop   |
//|   dispararia mucho menos y mas tarde.                            |
//|                                                                  |
//|   No es mirar dentro de la barra: en modo "solo aperturas" la    |
//|   barra 1 ya esta cerrada y su minimo es un dato conocido.       |
//|                                                                  |
//| UN ATR AUSENTE VALE CERO, NO INVALIDA LA ENTRADA                 |
//|   `atr_val = atr14[i] if not isnan else 0.0`: mientras el ATR    |
//|   calienta la estrategia SIGUE entrando, con el stop pegado al   |
//|   propio cierre. Saltarse esas barras perderia entradas reales.  |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: el fuente usa if/else.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraCierre = 13;                  // hora_cierre
input int      InpHoraSalida = 4;                   // hora_salida
input int      InpSmaN       = 38;                  // sma_n
input int      InpHoldBars   = 16;                  // hold_bars
input double   InpAtrMult    = 3.3975573017207434;  // atr_mult
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

#define ATR_FIJO 14

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double stop   = 0.0;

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

//--- ATR de media SIMPLE terminando en la barra `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
  {
   int total = n + 1;                    // el primer TR necesita su previa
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
   double minimo = iLow(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      double media = 0.0;
      if(t.hour == InpHoraCierre && Media(1, InpSmaN, media) && cierre > media)
        {
         double atr = 0.0;
         //--- Si el ATR no esta disponible vale CERO, no invalida la entrada.
         if(!AtrSimple(1, ATR_FIJO, atr))
            atr = 0.0;
         entrada = true; dentro = true; barras = 0;
         stop = cierre - InpAtrMult * atr;
        }
     }
   else
     {
      barras++;
      if(minimo <= stop || t.hour == InpHoraSalida || barras >= InpHoldBars)
        { salida = true; dentro = false; barras = 0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
