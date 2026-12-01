//+------------------------------------------------------------------+
//| OVER_xauusd_1h_036b6951.mq5                                      |
//| Prima de reapertura del oro: compra en el cierre de la sesion    |
//| americana cuando esa sesion cerro vendida y en la parte baja de  |
//| su propio rango, y suelta hold_bars barras despues.              |
//|                                                                  |
//| LA SESION ES UN GRUPO POR FECHA NATURAL, NO UNA VENTANA MOVIL    |
//|   `df.index.normalize().where(hora in [open, close])` agrupa por |
//|   FECHA: la apertura de sesion es el `open` de la primera barra  |
//|   del dia dentro de la franja, y el maximo y el minimo son       |
//|   cummax/cummin dentro de ese mismo dia. Como la senal solo se   |
//|   mira en la barra de us_close_hour -la ultima de la franja- el  |
//|   acumulado cubre la sesion entera. Se reconstruye caminando     |
//|   hacia atras desde la barra que decide mientras siga siendo el  |
//|   mismo dia natural y la hora no baje de us_open_hour.           |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA DESPLAZADA: PORT SIN ESTADO              |
//|   `exits = entries.shift(hold_bars)` y la entrada es funcion     |
//|   pura de la barra, asi que la salida de la barra 1 es la misma  |
//|   condicion evaluada en 1 + hold_bars. Sin cola ni calentamiento.|
//|                                                                  |
//| RANGO CERO DE SESION = SIN SENAL                                 |
//|   `rango.replace(0.0, np.nan)` deja pos_en_rango en NaN y la     |
//|   comparacion da falso.                                          |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpUsOpenHour  = 11;                   // us_open_hour
input int      InpUsCloseHour = 22;                   // us_close_hour
input double   InpPosCierre   = 0.33323727991227703;  // pos_cierre
input double   InpRetMinPct   = 0.7136980500617895;   // ret_min_pct
input int      InpHoldBars    = 7;                    // hold_bars
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

//--- Tope de barras que puede tener una sesion de un dia natural en 1h.
#define TOPE_SESION 26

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
   //--- es_cierre_sesion = (hora == us_close_hour) & mascara de sesion.
   if(s.hour != InpUsCloseHour || s.hour < InpUsOpenHour)
      return(false);

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);

   long dia = (long)t / 86400;

   double apertura = 0.0, maximo = 0.0, minimo = 0.0;
   bool hay = false;

   for(int k = desp; k < desp + TOPE_SESION; k++)
     {
      datetime tk = iTime(_Symbol, _Period, k);
      if(tk <= 0)
         break;
      if((long)tk / 86400 != dia)
         break;
      MqlDateTime sk;
      TimeToStruct(tk, sk);
      if(sk.hour < InpUsOpenHour || sk.hour > InpUsCloseHour)
         break;

      double hk = iHigh(_Symbol,  _Period, k);
      double lk = iLow(_Symbol,   _Period, k);
      if(!hay)
        { maximo = hk; minimo = lk; hay = true; }
      else
        {
         if(hk > maximo) maximo = hk;
         if(lk < minimo) minimo = lk;
        }
      //--- La ultima que sobrevive al bucle es la mas vieja del grupo:
      //--- ahi esta el "first" del groupby.
      apertura = iOpen(_Symbol, _Period, k);
     }

   if(!hay || apertura <= 0.0)
      return(false);

   double retorno = (cierre - apertura) / apertura * 100.0;
   double rango   = maximo - minimo;
   if(rango == 0.0)       // replace(0.0, nan): sin posicion en rango
      return(false);
   double posicion = (cierre - minimo) / rango;

   return(retorno <= -InpRetMinPct && posicion < InpPosCierre);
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
