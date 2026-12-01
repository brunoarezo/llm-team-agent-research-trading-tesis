//+------------------------------------------------------------------+
//| CALE_ndx_2h_0bf71d21.mq5                                         |
//| Patron de dia de la semana en el Nasdaq 2h: compra del bloque de |
//| las 14:00 de los primeros dias de la semana tras un viernes      |
//| debil.                                                           |
//|                                                                  |
//| EL RETORNO DEL VIERNES ES DIARIO Y VIENE DEL ULTIMO VIERNES      |
//| ESTRICTAMENTE ANTERIOR A HOY                                     |
//|   `daily_close.pct_change().where(viernes).ffill().shift(1)`:    |
//|   el retorno del cierre del viernes contra el cierre del dia     |
//|   CON DATOS anterior (normalmente jueves), arrastrado y luego    |
//|   desplazado un dia de la secuencia diaria. En cualquier barra   |
//|   vale el del ultimo viernes anterior al dia de hoy; en un       |
//|   viernes, el de la semana pasada. Si un viernes falta, vale el  |
//|   anterior a ese.                                                |
//|                                                                  |
//| LA HORA 14 ES CONSTANTE DEL FUENTE, NO PARAMETRO                 |
//|   `hour == 14`. dias_semana_fin = 0 significa solo lunes         |
//|   (`dow <= 0`).                                                  |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA CRUDA DESPLAZADA hold_bars BARRAS        |
//|   `exits = entries.shift(hold_bars)`: no hay maquina de estados. |
//|   Cada entrada cruda -se ejecute o no- produce una salida        |
//|   exactamente hold_bars barras despues. El port lleva una cola   |
//|   de cuentas atras.                                              |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDiasSemanaFin = 0;                     // dias_semana_fin
input double   InpUmbralRetorno = 0.038612475074178615;  // umbral_retorno
input int      InpHoldBars      = 5;                     // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define HORA_BLOQUE 14
// Barras de 2h hacia atras para encontrar el viernes anterior y el dia
// previo a ese: dos semanas con festivos son unas 170; 600 deja aire.
#define TOPE_BARRIDO 600

CTesisArnes arnes;

int g_pend[];      // cuentas atras de las entradas crudas
int g_n_pend = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int DowDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return((st.day_of_week + 6) % 7);   // lunes 0, como pandas
  }

int HoraDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return(st.hour);
  }

long DiaDe(const int desp)
  {
   return((long)iTime(_Symbol, _Period, desp) / 86400);
  }

//+------------------------------------------------------------------+
//| Retorno diario del ultimo viernes estrictamente anterior al dia   |
//| de la barra 1: cierre de su ultima barra sobre el cierre de la    |
//| ultima barra del dia con datos anterior a ese viernes.            |
//+------------------------------------------------------------------+
bool RetornoUltimoViernes(double &ret)
  {
   long dia_hoy = DiaDe(1);
   int barra_v = -1;
   for(int k = 2; k < TOPE_BARRIDO; k++)
     {
      if(iTime(_Symbol, _Period, k) == 0) return(false);
      if(DiaDe(k) == dia_hoy) continue;
      //--- Yendo hacia atras, la primera barra de un viernes es su ultima.
      if(DowDe(k) == 4) { barra_v = k; break; }
     }
   if(barra_v < 0) return(false);
   long dia_v = DiaDe(barra_v);
   double c_v = iClose(_Symbol, _Period, barra_v);

   for(int k = barra_v + 1; k < barra_v + TOPE_BARRIDO; k++)
     {
      if(iTime(_Symbol, _Period, k) == 0) return(false);
      if(DiaDe(k) == dia_v) continue;
      double c_prev = iClose(_Symbol, _Period, k);
      if(c_prev <= 0.0 || c_v <= 0.0) return(false);
      ret = c_v / c_prev - 1.0;
      return(true);
     }
   return(false);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   //--- Salida: cada entrada cruda vence hold_bars barras despues.
   bool salida = false;
   int vivos = 0;
   for(int k = 0; k < g_n_pend; k++)
     {
      g_pend[k]--;
      if(g_pend[k] <= 0) { salida = true; continue; }
      g_pend[vivos++] = g_pend[k];
     }
   g_n_pend = vivos;

   //--- Entrada cruda.
   bool entrada = false;
   if(HoraDe(1) == HORA_BLOQUE && DowDe(1) <= InpDiasSemanaFin)
     {
      double ret = 0.0;
      if(RetornoUltimoViernes(ret) && ret < InpUmbralRetorno)
         entrada = true;
     }
   if(entrada)
     {
      ArrayResize(g_pend, g_n_pend + 1);
      g_pend[g_n_pend++] = InpHoldBars;
     }

   //--- Conflicto: 0 barras. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
