//+------------------------------------------------------------------+
//| TREN_xauusd_4h_c9120b78.mq5                                      |
//| Ruptura del canal de maximos de n_entrada barras en el oro 4h;   |
//| salida por canal de minimos corto o por trailing de ATR desde el |
//| maximo de CIERRES de la operacion.                               |
//|                                                                  |
//| LA ENTRADA ES CRUDA, LA SALIDA NO                                |
//|   `entries = (close > donchian_high_entry) & notna()` se emite   |
//|   en 632 barras y se escribe entera en la serie, sin filtrar por |
//|   posicion. Las salidas salen de un bucle con estado y son 120.  |
//|   El port emite la entrada CRUDA y deja que el arnes filtre, que |
//|   es lo que hace el motor.                                       |
//|                                                                  |
//| EL TRAILING SIGUE AL MAXIMO DE CIERRES                           |
//|   `peak_close` arranca en el CIERRE de la barra de entrada (no   |
//|   en su maximo) y se actualiza con el cierre de cada barra ANTES |
//|   de comprobar la salida: `close < peak_close - atr_mult * atr`. |
//|                                                                  |
//| indicators() CALCULA UN trailing_stop_level QUE NADIE USA        |
//|   `close.expanding().max() - atr_mult * atr` esta en             |
//|   indicators(), pero generate_signals() NO llama a indicators():|
//|   recalcula todo y lleva su propio pico por operacion. Portar el |
//|   expanding seria portar codigo muerto.                          |
//|                                                                  |
//| LOS CANALES EXCLUYEN LA BARRA QUE DECIDE                         |
//|   `.rolling(n).max().shift(1)` sobre high y `.min().shift(1)`    |
//|   sobre low: empiezan en la barra 2. El ATR es media SIMPLE del  |
//|   True Range e INCLUYE la barra 1.                               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNEntrada = 52;                  // n_entrada
input int      InpNSalida  = 16;                  // n_salida
input int      InpAtrN     = 21;                  // atr_n
input double   InpAtrMult  = 2.559280676588495;   // atr_mult
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro = false;
double pico   = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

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

//--- Media SIMPLE del True Range de `n` barras terminando en `desp`.
bool AtrMedia(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double s = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      s += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal_alto = 0.0, canal_bajo = 0.0, atr = 0.0;
   bool hay_alto = MaxAltos(2, InpNEntrada, canal_alto);
   bool hay_bajo = MinBajos(2, InpNSalida, canal_bajo);
   bool hay_atr  = AtrMedia(1, InpAtrN, atr);

   //--- Senal de entrada CRUDA: se emite este en posicion o no.
   bool entrada = hay_alto && (c1 > canal_alto);

   bool salida = false;
   if(!dentro)
     {
      if(entrada)
        { dentro = true; pico = c1; }
     }
   else
     {
      if(c1 > pico) pico = c1;
      bool canal     = hay_bajo && (c1 < canal_bajo);
      bool trailing  = hay_atr  && (c1 < pico - InpAtrMult * atr);
      if(canal || trailing)
        { salida = true; dentro = false; pico = 0.0; }
     }

   //--- Conflicto: 0 barras. La guarda queda igual, por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
