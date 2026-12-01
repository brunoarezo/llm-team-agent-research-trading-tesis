//+------------------------------------------------------------------+
//| OVER_xauusd_1h_893ae24a.mq5                                      |
//| Sobrenoche del oro con filtro de tendencia: compra a la hora de  |
//| cierre si la tendencia venia arriba, y suelta al romperla o al   |
//| agotarse el plazo.                                               |
//|                                                                  |
//| LA ENTRADA MIRA LA BARRA ANTERIOR, LA SALIDA LA ACTUAL           |
//|   El fuente compara `close.shift(1) > sma.shift(1)`: el cierre   |
//|   ANTERIOR contra la media ANTERIOR. La salida, en cambio, usa   |
//|   `close[i] < sma[i]`, los dos de la barra que decide.           |
//|                                                                  |
//|   No es una inconsistencia que haya que corregir: es lo que el   |
//|   motor ejecuto, y con la media de 162 barras las dos versiones  |
//|   difieren en las barras justo sobre el cruce.                   |
//|                                                                  |
//| EN LA BARRA QUE SALE SE PUEDE ENTRAR, Y ENTONCES NO PASA NADA    |
//|   El fuente comprueba la salida y despues, sin `else`, la        |
//|   entrada. Como la hora de entrada es tambien la hora en que se  |
//|   agota el plazo, hay 3 barras de 681 donde las dos senales      |
//|   salen a la vez.                                                |
//|                                                                  |
//|   `from_signals` se llama sin `conflict_mode`. Medido sobre esas |
//|   3 barras: el motor NO abre ni cierra en ninguna. Sin esta      |
//|   guarda el port cerraba ahi y salia una barra antes que Python  |
//|   —el 99,56% de salidas coincidentes en vez del 100%—.           |
//|                                                                  |
//|   La maquina de estados SI las procesa, igual que el fuente: los |
//|   dos estados divergen a proposito, el del EA reproduce las      |
//|   SENALES y el del arnes las posiciones.                         |
//|                                                                  |
//| El plazo cuenta desde la barra de entrada: `i - abierta`, asi    |
//| que la barra siguiente a la apertura vale 1.                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSmaPeriod  = 162;   // sma_period
input int      InpHoldBars   = 26;    // hold_bars
input int      InpHoraCierre = 21;    // hora_cierre
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

bool dentro  = false;
int  abierta = 0;      // barras transcurridas desde la entrada

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n)
      return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double previo = iClose(_Symbol, _Period, 2);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   double media = 0.0, media_prev = 0.0;
   bool hay      = Media(1, InpSmaPeriod, media);
   bool hay_prev = Media(2, InpSmaPeriod, media_prev);

   //--- Entrada: cierre ANTERIOR sobre media ANTERIOR. Ver la cabecera.
   bool condicion = (t.hour == InpHoraCierre) && hay_prev && previo > 0.0
                    && (previo > media_prev);

   bool salida = false;
   if(dentro)
     {
      abierta++;
      bool roto = hay && (cierre < media);
      if(abierta >= InpHoldBars || roto)
        { salida = true; dentro = false; abierta = 0; }
     }
   //--- Sin `else`: la barra que cierra puede volver a abrir.
   if(!dentro && condicion)
     { dentro = true; abierta = 0; }

   //--- Conflicto: el motor ignora las dos senales. Ver la cabecera.
   if(!(salida && condicion))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && condicion)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
