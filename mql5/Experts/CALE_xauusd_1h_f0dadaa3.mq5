//+------------------------------------------------------------------+
//| CALE_xauusd_1h_f0dadaa3.mq5                                      |
//| Prima de fin de semana en el oro 1h: compra la ultima barra      |
//| candidata del viernes y suelta en la primera barra del lunes con |
//| hora >= monday_hour.                                             |
//|                                                                  |
//| LA ENTRADA DEL FUENTE MIRA HACIA ADELANTE Y NO ES PORTABLE ENTERA|
//|   last_of_day_candidate recorre j = i+1 hacia el futuro dentro   |
//|   del mismo dia natural: una barra es entrada si NINGUNA barra   |
//|   POSTERIOR del viernes es candidata. En el tester la barra 1 es |
//|   la ultima cerrada y esas barras aun no existen.                |
//|                                                                  |
//|   El port emite solo los casos que se pueden decidir sin futuro: |
//|   (a) hora == friday_hour, porque toda barra posterior del dia   |
//|       tiene hora mayor y friday_valid exige hora <= friday_hour; |
//|   (b) la barra 1 es la ultima del dia natural, que se sabe por   |
//|       la marca de tiempo de la barra 0 (nunca por su precio).    |
//|   Medido sobre el parquet: 177 de las 238 entradas. Las 61       |
//|   restantes son viernes en los que la barra de las 22 dejo de    |
//|   ser candidata (week_return subio de cero) y la entrada quedo   |
//|   en una barra anterior: indecidible en la barra que decide.     |
//|   Cada una es una operacion que falta, no una desplazada.        |
//|                                                                  |
//| week_return SON BARRAS, NO SEMANAS                               |
//|   close / close.shift(week_lookback) - 1 con 148 barras de 1h.   |
//|   Con require_weak_week = 1 el NaN NO desactiva el filtro: el    |
//|   fuente lo fuerza a falso, asi que sin las 148 barras no hay    |
//|   entrada.                                                       |
//|                                                                  |
//| LA SALIDA NO SE EVALUA EN LA BARRA DE ENTRADA                    |
//|   El fuente hace `continue` tras entrar, asi que la primera      |
//|   barra candidata a salida es la siguiente. El estado se         |
//|   calienta sobre la historia previa al arranque desplazado del   |
//|   tester, acotada a InpDesde.                                    |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpFridayHour      = 22;   // friday_hour
input int      InpMondayHour      = 3;    // monday_hour
input int      InpWeekLookback    = 148;  // week_lookback
input int      InpRequireWeakWeek = 1;    // require_weak_week
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos   = false;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- candidate_entry: viernes con hora <= friday_hour y semana debil.
bool Candidata(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.day_of_week != 5) return(false);       // viernes: pandas 4, MqlDateTime 5
   if(st.hour > InpFridayHour) return(false);

   if(InpRequireWeakWeek != 1)
      return(true);

   double c[];
   int n = InpWeekLookback + 1;
   if(InpWeekLookback < 1) return(false);
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double base = c[0];                          // barra desp + week_lookback
   if(base == 0.0) return(false);
   return((c[n - 1] / base - 1.0) <= 0.0);
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);

   //--- Entrada: candidata Y decidible sin mirar el futuro.
   bool senal = false;
   if(Candidata(desp))
     {
      bool cierra_dia = (st.hour == InpFridayHour);
      if(!cierra_dia)
        {
         datetime tn = iTime(_Symbol, _Period, desp - 1);   // solo la marca de tiempo
         cierra_dia = (tn == 0) || ((long)tn / 86400 != (long)t / 86400);
        }
      senal = cierra_dia;
     }

   if(!g_en_pos && senal)
     {
      entrada  = true;
      g_en_pos = true;
      return(true);                              // el fuente hace `continue`
     }

   if(g_en_pos && st.day_of_week == 1 && st.hour >= InpMondayHour)
     {
      salida   = true;
      g_en_pos = false;
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CALE_f0dadaa3: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
