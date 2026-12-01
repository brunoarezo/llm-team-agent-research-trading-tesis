//+------------------------------------------------------------------+
//| TREN_xauusd_2h_b10f4138.mq5                                      |
//| Seguimiento de tendencia en el oro: ruptura del maximo de cierres|
//| sobre la media larga; salida por trailing de ATR desde el pico   |
//| de cierres o por stop duro bajo la media.                        |
//|                                                                  |
//| LA RUPTURA INCLUYE LA BARRA QUE DECIDE                           |
//|   `close >= close.rolling(breakout_n).max()`: el maximo NO va    |
//|   desplazado, asi que la ventana termina en la barra 1 y la      |
//|   condicion equivale a "la barra 1 es el maximo de la ventana".  |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES LA DEL FUENTE                           |
//|   El bucle de Python solo entra estando plano y solo sale estando|
//|   dentro, asi que entradas y salidas alternan y coinciden con el |
//|   motor. Se lleva `dentro` aparte de `Abierto()` igual: en la    |
//|   etapa 2 un cierre diferido no debe mover la logica.            |
//|                                                                  |
//| EL PICO SE ACTUALIZA ANTES DEL `continue`                        |
//|   `peak_close = max(peak_close, close)` corre aunque los         |
//|   indicadores no sean validos; despues, sin `valid`, no se       |
//|   evalua la salida. El trailing usa el ATR de la barra actual    |
//|   (media SIMPLE del TR, nunca iATR) y el stop duro es            |
//|   `sma * (1 - stop_frac)`.                                       |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0. Primera entrada  |
//| de Python el 2018-06-07, despues del arranque del tester: sin    |
//| Calentar().                                                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSmaN      = 207;                   // sma_n
input int      InpBreakoutN = 40;                    // breakout_n
input int      InpAtrN      = 17;                    // atr_n
input double   InpTrailAtr  = 2.0297227030149245;    // trail_atr
input double   InpStopFrac  = 0.006007248190486839;  // stop_frac
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool   dentro = false;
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

//--- Maximo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- ATR de media SIMPLE de `n` barras terminando en `desp` (sin desplazar).
bool AtrSimpleAqui(const int desp, const int n, double &salida)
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

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double sma = 0.0, atr = 0.0, maximo = 0.0;
   bool hay_sma = Media(1, InpSmaN, sma);
   bool hay_atr = AtrSimpleAqui(1, InpAtrN, atr);
   bool hay_max = MaxCierres(1, InpBreakoutN, maximo);
   bool valido  = hay_sma && hay_atr;

   bool entrada_cruda = valido && hay_max && (c1 > sma) && (c1 >= maximo);

   //--- Maquina de estados del Python.
   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(entrada_cruda)
        { entrada = true; dentro = true; pico = c1; }
     }
   else
     {
      if(c1 > pico) pico = c1;
      if(valido)
        {
         double trailing = pico - InpTrailAtr * atr;
         double duro     = sma * (1.0 - InpStopFrac);
         if(c1 < trailing || c1 < duro)
           { salida = true; dentro = false; pico = 0.0; }
        }
     }

   //--- Conflicto: 0 barras en el fuente. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
