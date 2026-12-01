//+------------------------------------------------------------------+
//| OVER_xauusd_1h_07c6b43f.mq5                                      |
//| Prima de sobrenoche del oro: compra a una hora fija de lunes a   |
//| viernes y suelta un numero fijo de barras despues.               |
//|                                                                  |
//| LAS SALIDAS SON LAS ENTRADAS DESPLAZADAS                         |
//|   `exit_positions = entry_positions + hold_bars`. NO hay maquina |
//|   de estados: cada SENAL de entrada —haya abierto o no— produce  |
//|   una senal de salida doce barras despues.                       |
//|                                                                  |
//|   Con 1.976 entradas y solo 12 barras de plazo, la mayoria caen  |
//|   estando ya dentro y el motor las ignora; el arnes hace lo      |
//|   mismo. Pero la COLA de salidas avanza igual, opere o no, y por |
//|   eso va en un buffer circular y no en un contador de posicion.  |
//|                                                                  |
//| DE LUNES A VIERNES                                               |
//|   `dayofweek <= 4` en pandas es lunes a viernes. En MqlDateTime  |
//|   el domingo es 0, asi que el rango equivalente es [1, 5] — y    |
//|   escribir <= 4 aqui dejaria fuera el viernes y metería el       |
//|   domingo.                                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada = 22;   // hora_entrada
input int      InpHoldBars    = 12;   // hold_bars
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

bool g_cola[];
int  g_pos = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   ArrayResize(g_cola, InpHoldBars);
   ArrayInitialize(g_cola, false);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   //--- La salida de ahora es la senal de hold_bars barras atras.
   bool salida = g_cola[g_pos];

   bool entrada = (t.hour == InpHoraEntrada)
                  && (t.day_of_week >= 1 && t.day_of_week <= 5);

   //--- La cola avanza SIEMPRE, se opere o no.
   g_cola[g_pos] = entrada;
   g_pos = (g_pos + 1) % InpHoldBars;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
