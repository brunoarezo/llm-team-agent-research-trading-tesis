//+------------------------------------------------------------------+
//| OVER_xagusd_1h_cb223146.mq5                                      |
//| Prima de inventario del cierre semanal en la plata: compra el    |
//| viernes a hora_cierre si el rango de esa barra es menor que el   |
//| habitual y el cierre no esta en el minimo del canal, y suelta    |
//| exactamente hold_bars barras despues.                            |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA DESPLAZADA: PORT SIN ESTADO              |
//|   El fuente marca `salidas[i + hold_bars] = True` para CADA      |
//|   entrada, sin mirar si hay posicion. Como la condicion de       |
//|   entrada es funcion pura de la barra, la salida de la barra 1   |
//|   es la misma condicion evaluada en la barra 1 + hold_bars: no   |
//|   hace falta cola ni calentamiento, se recalcula con CopyXxx.    |
//|                                                                  |
//| EL VIERNES DE pandas ES EL 5 DE MqlDateTime                      |
//|   `dayofweek == 4` es lunes=0; en MqlDateTime domingo=0, asi que |
//|   viernes es day_of_week == 5.                                   |
//|                                                                  |
//| LA VENTANA INCLUYE LA BARRA QUE DECIDE                           |
//|   `rolling(n_rango)` sin shift: el rango medio y el minimo van   |
//|   de la barra actual hacia atras, n_rango barras contando esa.   |
//|   min_periods = n_rango, asi que si falta historia no hay senal  |
//|   (equivale al `datos_validos` del fuente).                      |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraCierre = 20;                  // hora_cierre
input double   InpKRango     = 0.9597461819619812;  // k_rango
input int      InpNRango     = 47;                  // n_rango
input int      InpHoldBars   = 71;                  // hold_bars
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
   //--- viernes (pandas 4 = MqlDateTime 5) a hora_cierre.
   if(s.day_of_week != 5 || s.hour != InpHoraCierre)
      return(false);

   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp, InpNRango, h) != InpNRango) return(false);
   if(CopyLow(_Symbol,  _Period, desp, InpNRango, l) != InpNRango) return(false);

   double suma = 0.0;
   for(int i = 0; i < InpNRango; i++)
      suma += h[i] - l[i];
   double rango_medio = suma / InpNRango;
   double minimo_n    = l[ArrayMinimum(l)];

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);
   double rango = iHigh(_Symbol, _Period, desp) - iLow(_Symbol, _Period, desp);

   return(rango < InpKRango * rango_medio && cierre > minimo_n);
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
