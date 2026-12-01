//+------------------------------------------------------------------+
//| OVER_xauusd_1h_264c2984.mq5                                      |
//| Prima de riesgo overnight del oro: compra a hora_cierre cuando   |
//| esa barra tiene menos rango que la mediana reciente y cierra por |
//| encima de su punto medio, y suelta hold_bars barras despues.     |
//|                                                                  |
//| LA MEDIANA ES DE BARRAS CONSECUTIVAS, NO POR HORA DEL DIA        |
//|   Pese al comentario del fuente, `rango.rolling(n_rango,         |
//|   min_periods=n_rango).median()` corre sobre la serie entera y   |
//|   INCLUYE la barra que decide. La comparacion es estricta        |
//|   (`rango < mediana`), asi que una barra que fuera exactamente   |
//|   la mediana no entra.                                           |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA DESPLAZADA: PORT SIN ESTADO              |
//|   `exit_positions = entry_positions + hold_bars` se marca para   |
//|   CADA entrada, haya posicion o no. Como la entrada es funcion   |
//|   pura de la barra, la salida de la barra 1 es la misma          |
//|   condicion evaluada en 1 + hold_bars: sin cola ni calentamiento.|
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraCierre = 18;                 // hora_cierre
input int      InpNRango     = 10;                 // n_rango
input int      InpHoldBars   = 11;                 // hold_bars
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Condicion de entrada CRUDA en la barra cerrada `desp`.
bool SenalEntrada(const int desp)
  {
   if(desp < 0)
      return(false);

   datetime t = iTime(_Symbol, _Period, desp);
   if(t <= 0)
      return(false);
   MqlDateTime s;
   TimeToStruct(t, s);
   if(s.hour != InpHoraCierre)
      return(false);

   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp, InpNRango, h) != InpNRango) return(false);
   if(CopyLow(_Symbol,  _Period, desp, InpNRango, l) != InpNRango) return(false);

   double rangos[];
   ArrayResize(rangos, InpNRango);
   for(int i = 0; i < InpNRango; i++)
      rangos[i] = h[i] - l[i];

   //--- La barra que decide es la mas nueva del bloque: indice n-1.
   double rango = rangos[InpNRango - 1];

   ArraySort(rangos);
   double mediana = (InpNRango % 2 == 1)
                    ? rangos[InpNRango / 2]
                    : 0.5 * (rangos[InpNRango / 2 - 1] + rangos[InpNRango / 2]);

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);
   double punto_medio = (iHigh(_Symbol, _Period, desp) + iLow(_Symbol, _Period, desp)) / 2.0;

   return(rango < mediana && (cierre - punto_medio) > 0.0);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = SenalEntrada(1);
   bool salida  = SenalEntrada(1 + InpHoldBars);

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
