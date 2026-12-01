//+------------------------------------------------------------------+
//| TREN_xauusd_4h_1491548b.mq5                                      |
//| Momentum de mom_n barras en el oro con filtro de media, cierre   |
//| en la parte alta de la vela y salida por media, por minimo       |
//| previo o por plazo.                                              |
//|                                                                  |
//| ENTRADAS Y SALIDAS SALEN DE LA MISMA MAQUINA DE ESTADOS          |
//|   El bucle escribe `entries[i]` solo al entrar de verdad, y      |
//|   entrada y salida vienen de un if/else: nunca coinciden y tras  |
//|   una salida no se reentra en la misma barra. 0 conflictos.      |
//|                                                                  |
//| EL PLAZO CUENTA BARRAS EN POSICION                               |
//|   `bars_in_trade` arranca en 0 en la barra de entrada, se        |
//|   incrementa ANTES de comprobar la salida y sale con `>=`.       |
//|   Con hold_max=14, la salida por tiempo cae 14 barras despues.   |
//|                                                                  |
//| EL STOP ESTRUCTURAL EXCLUYE LA BARRA ACTUAL                      |
//|   `low.rolling(mom_n).min().shift(1)`: minimo de las mom_n       |
//|   barras PREVIAS, leido desde la barra 2.                        |
//|                                                                  |
//| LA POSICION EN LA VELA ES NaN SI high == low                     |
//|   `(high - low).replace(0.0, nan)`: una vela sin rango invalida  |
//|   la entrada, no la fuerza.                                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSmaN      = 20;                  // sma_n
input int      InpMomN      = 9;                   // mom_n
input int      InpHoldMax   = 14;                  // hold_max
input double   InpPosThresh = 0.7407780789471519;  // pos_thresh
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

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double sma = 0.0, stop_nivel = 0.0;
   bool hay_sma  = Media(1, InpSmaN, sma);
   bool hay_stop = MinBajos(2, InpMomN, stop_nivel);

   //--- `close.shift(mom_n)` y `pct_change(mom_n)` comparten la referencia.
   double c_ago = iClose(_Symbol, _Period, 1 + InpMomN);
   bool hay_ago = (c_ago > 0.0);
   double mom_ret = hay_ago ? (c1 / c_ago - 1.0) : 0.0;

   double rango = h1 - l1;
   bool hay_pos = (rango != 0.0);
   double bar_pos = hay_pos ? (c1 - l1) / rango : 0.0;

   bool valido = hay_sma && hay_ago && hay_stop && hay_pos;
   bool cond_entrada = valido
                       && c1 > sma
                       && mom_ret > 0.0
                       && c1 > c_ago
                       && bar_pos > InpPosThresh;

   bool bajo_sma = hay_sma && (c1 < sma);
   bool rompe_stop = hay_stop && (c1 < stop_nivel);

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      if(bajo_sma || rompe_stop || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }
   else
     {
      if(cond_entrada)
        { entrada = true; dentro = true; barras = 0; }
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
