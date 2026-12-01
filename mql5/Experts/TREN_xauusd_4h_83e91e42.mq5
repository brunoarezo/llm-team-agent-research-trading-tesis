//+------------------------------------------------------------------+
//| TREN_xauusd_4h_83e91e42.mq5                                      |
//| Continuacion de tendencia en el oro: dos medias alineadas, barra |
//| previa de rango contenido y cierre al alza; salida por cruce bajo|
//| la media rapida o por plazo.                                     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 38 VECES                     |
//|   Las entradas devueltas son las CRUDAS (no pasan por el bucle); |
//|   las salidas si salen de la maquina de estados. En esas barras  |
//|   el motor NO abre ni cierra, pero el estado del Python si sale  |
//|   y en la barra siguiente puede volver a "entrar" aunque el motor|
//|   siga dentro, reiniciando su cuenta de plazo. Por eso la maquina|
//|   de estados de aqui es INDEPENDIENTE de `Abierto()` (mismo      |
//|   patron que TREN_xauusd_4h_292527f4).                           |
//|                                                                  |
//| EL ORDEN DEL BUCLE                                               |
//|   Primero, si esta dentro, suma la barra y sale por cruce o por  |
//|   `>= hold_max`. Despues, si quedo plano y hay entrada cruda y NO |
//|   hubo salida en esta barra, entra con la cuenta en 0.           |
//|                                                                  |
//| LA BARRA "CALMA" ES LA ANTERIOR, CON EL ATR ANTERIOR             |
//|   `high.shift(1) - low.shift(1) < range_mult * atr.shift(1)`: el |
//|   rango de la barra 2 contra el ATR (media SIMPLE del TR, nunca  |
//|   iATR) que termina en la barra 2.                               |
//|                                                                  |
//| Primera entrada de Python el 2018-08-31, despues del arranque:   |
//| sin Calentar().                                                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaFast    = 31;                   // ma_fast
input int      InpMaSlow    = 127;                  // ma_slow
input int      InpAtrLen    = 39;                   // atr_len
input double   InpRangeMult = 0.6492930354055672;   // range_mult
input int      InpHoldMax   = 38;                   // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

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
   double c2 = iClose(_Symbol, _Period, 2);
   double h2 = iHigh(_Symbol,  _Period, 2);
   double l2 = iLow(_Symbol,   _Period, 2);
   if(c1 <= 0.0)
      return;

   double rapida = 0.0, lenta = 0.0, atr_prev = 0.0;
   bool hay_rapida = Media(1, InpMaFast, rapida);
   bool hay_lenta  = Media(1, InpMaSlow, lenta);
   bool hay_atr    = AtrSimpleAqui(2, InpAtrLen, atr_prev);

   bool alineada = hay_lenta && (c1 > lenta) && hay_rapida && (rapida > lenta);
   bool calma    = hay_atr && (c2 > 0.0) && ((h2 - l2) < InpRangeMult * atr_prev);
   bool impulso  = (c2 > 0.0) && (c1 > c2);

   //--- Entrada CRUDA, tal como la devuelve generate_signals.
   bool entrada = alineada && calma && impulso;
   bool cruce   = hay_rapida && (c1 < rapida);

   //--- Maquina de estados del Python, independiente del arnes.
   bool salida = false;
   if(dentro)
     {
      barras++;
      if(cruce || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }
   if(!dentro && entrada && !salida)
     { dentro = true; barras = 0; }

   //--- Conflicto: 38 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
