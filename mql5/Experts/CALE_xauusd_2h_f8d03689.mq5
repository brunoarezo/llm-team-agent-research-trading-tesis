//+------------------------------------------------------------------+
//| CALE_xauusd_2h_f8d03689.mq5                                      |
//| Fin de semana en el oro 2h: compra la ULTIMA barra candidata del |
//| viernes (hora <= hora_entrada y semana no disparada al alza) y   |
//| suelta hold_bars barras despues de la reapertura, o antes si el  |
//| retorno desde la entrada llega a obj_bps.                        |
//|                                                                  |
//| LA ENTRADA DEL FUENTE MIRA HACIA ADELANTE (POSIBLE FUGA)         |
//|   generate_signals marca, por semana, la ultima barra candidata: |
//|   una barra del viernes es entrada si NINGUNA barra posterior    |
//|   del viernes con hora <= hora_entrada es candidata. Que la de   |
//|   las 20:00 deje de ser candidata depende de su cierre, que en   |
//|   la barra que decide (la anterior) todavia no existe. Es la     |
//|   misma fuga que CALE_xauusd_1h_f0dadaa3.                        |
//|                                                                  |
//|   El port emite solo lo decidible sin futuro: la barra 1 es      |
//|   candidata y la barra 0 (por su marca de tiempo, nunca por su   |
//|   precio) no es un viernes de la misma semana con hora <=        |
//|   hora_entrada. Medido sobre el parquet: 281 de las 329          |
//|   entradas; las 48 restantes son viernes en que la barra de las  |
//|   20:00 no fue candidata y la entrada quedo en una anterior.     |
//|   Cada una es una operacion que falta, no una desplazada: el     |
//|   port no puede pasar la puerta (280 de 328 = 85,4%).            |
//|                                                                  |
//| LA SEMANA ES W-SUN (LUNES A DOMINGO), POR SUS BARRAS             |
//|   ret_week_so_far = close / primer cierre de la semana - 1.      |
//|   El umbral es ret_cap * std(ddof=1) de los retornos completos   |
//|   (ultimo / primer cierre) de las vol_n semanas ANTERIORES con   |
//|   barras, min_periods = max(5, vol_n // 2). Sin umbral no hay    |
//|   candidata (fillna(False)).                                     |
//|                                                                  |
//| LA SALIDA                                                        |
//|   La reapertura es la primera barra de otra semana. Desde ahi se |
//|   cuentan barras por posicion: sale en la primera con            |
//|   close / entry_price - 1 >= obj_bps / 10000, o en la            |
//|   reapertura + hold_bars - 1. El precio de entrada es el cierre  |
//|   de la barra que decide.                                        |
//|                                                                  |
//| SIN Calentar(): el unico estado es el de la operacion abierta, y |
//| entrar solo pasa en una entrada. ENTRADA Y SALIDA EN LA MISMA    |
//| BARRA: 0 VECES. La guarda queda.                                 |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada = 21;                   // hora_entrada
input int      InpHoldBars    = 3;                    // hold_bars
input double   InpRetCap      = 0.5402948709470281;   // ret_cap
input int      InpVolN        = 13;                   // vol_n (semanas)
input double   InpObjBps      = 65.07093521562136;    // obj_bps
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_RETROCESO 3000

CTesisArnes arnes;

bool     g_en_pos      = false;
double   g_precio      = 0.0;
datetime g_semana_ent  = 0;      // lunes de la semana de entrada
int      g_k           = -1;     // barras desde la reapertura; -1 antes de ella

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Lunes de la semana de `t`. El 1 de enero de 1970 fue jueves: +3.
datetime LunesDe(const datetime t)
  {
   long dias = (long)t / 86400;
   long semana = (dias + 3) / 7;
   return((datetime)((semana * 7 - 3) * 86400));
  }

//--- Viernes con hora <= hora_entrada (sin mirar el precio).
bool ViernesEnHora(const datetime t)
  {
   MqlDateTime st;
   TimeToStruct(t, st);
   return(st.day_of_week == 5 && st.hour <= InpHoraEntrada);   // viernes: pandas 4, MqlDateTime 5
  }

//--- friday_candidates del fuente en la barra `desp`.
bool Candidata(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   double c = iClose(_Symbol, _Period, desp);
   if(t == 0 || c <= 0.0) return(false);
   if(!ViernesEnHora(t)) return(false);

   //--- Primer cierre de la semana en curso.
   datetime semana = LunesDe(t);
   int s = desp;
   while(s + 1 < desp + MAX_RETROCESO)
     {
      datetime ts = iTime(_Symbol, _Period, s + 1);
      if(ts == 0 || LunesDe(ts) != semana) break;
      s++;
     }
   double primero = iClose(_Symbol, _Period, s);
   if(primero <= 0.0) return(false);

   //--- Retornos completos de las vol_n semanas anteriores, de la mas nueva a la mas vieja.
   int minimo = MathMax(5, InpVolN / 2);
   double rets[];
   ArrayResize(rets, MathMax(1, InpVolN));
   int n = 0;
   int k = s + 1;
   while(n < InpVolN && k < desp + MAX_RETROCESO)
     {
      datetime tk = iTime(_Symbol, _Period, k);
      if(tk == 0) break;
      datetime sk = LunesDe(tk);
      double ultimo = iClose(_Symbol, _Period, k);     // ultima barra de esa semana
      //--- Hasta la primera barra de esa semana (o la mas vieja disponible).
      while(k + 1 < desp + MAX_RETROCESO)
        {
         datetime tj = iTime(_Symbol, _Period, k + 1);
         if(tj == 0 || LunesDe(tj) != sk) break;
         k++;
        }
      double inicial = iClose(_Symbol, _Period, k);
      if(inicial <= 0.0 || ultimo <= 0.0) break;
      rets[n] = ultimo / inicial - 1.0;
      n++;
      k++;
     }
   if(n < minimo || n < 2) return(false);

   double media = 0.0;
   for(int j = 0; j < n; j++) media += rets[j];
   media /= n;
   double var = 0.0;
   for(int j = 0; j < n; j++) var += (rets[j] - media) * (rets[j] - media);
   double sd = MathSqrt(var / (n - 1));

   return((c / primero - 1.0) < InpRetCap * sd);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   double c = iClose(_Symbol, _Period, 1);
   if(t == 0 || c <= 0.0)
      return;

   bool entrada = false, salida = false;

   //--- Salida de la operacion en curso.
   if(g_en_pos)
     {
      if(g_k >= 0 || LunesDe(t) != g_semana_ent)
        {
         g_k++;                                        // 0 en la reapertura
         bool objetivo = (c / g_precio - 1.0) >= InpObjBps / 10000.0;
         if(objetivo || g_k >= InpHoldBars - 1)
           {
            salida = true;
            g_en_pos = false;
           }
        }
     }

   //--- Entrada: solo si la barra 1 es la ultima candidata posible del viernes.
   if(Candidata(1))
     {
      datetime t0 = iTime(_Symbol, _Period, 0);
      bool otra_posible = (t0 != 0) && ViernesEnHora(t0) && LunesDe(t0) == LunesDe(t);
      if(!otra_posible)
        {
         entrada = true;
         if(!g_en_pos)
           {
            g_en_pos     = true;
            g_precio     = c;
            g_semana_ent = LunesDe(t);
            g_k          = -1;
           }
        }
     }

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
