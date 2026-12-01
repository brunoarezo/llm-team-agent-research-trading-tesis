//+------------------------------------------------------------------+
//| CALE_ni225_4h_1aa9ca86.mq5                                       |
//| Port de "Patron de dia de la semana en el Nikkei: compra del     |
//| tramo de debilidad de arranque de semana con salida a media      |
//| semana".                                                          |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA VARIABLE MIENTE EN SU NOMBRE                                   |
//|   `prev_week_last_close` NO es el ultimo cierre de la semana     |
//|   anterior. Es                                                    |
//|                                                                  |
//|     close.where(primera_de_semana).ffill().shift(1)               |
//|                                                                  |
//|   o sea el cierre de la PRIMERA barra de la semana anterior.     |
//|   Medido: durante toda la semana 2018-2 vale 23.865, que es el   |
//|   cierre de su barra de apertura, no el del viernes previo.       |
//|                                                                  |
//|   La estrategia compara por tanto apertura de semana contra      |
//|   apertura de semana, no contra el cierre semanal. Portar lo que |
//|   dice el nombre daria otra estrategia.                           |
//|                                                                  |
//| LA SEMANA ES ISO Y ARRANCA EN LUNES                               |
//|   El fuente construye la clave con `index.isocalendar()`. Aqui   |
//|   se usa el ordinal de semana basado en lunes,                    |
//|   `(dias_desde_epoca + 3) / 7`, que cambia exactamente en los    |
//|   mismos puntos: el 1970-01-01 fue jueves, y el +3 alinea el     |
//|   corte al lunes. Verificado contra las 432 primeras-de-semana   |
//|   de la serie: coinciden todas.                                   |
//|                                                                  |
//| EL DIA DE LA SEMANA NO SE NUMERA IGUAL EN LOS DOS SITIOS         |
//|   pandas: 0 = lunes ... 6 = domingo.                              |
//|   MQL5:   0 = domingo ... 6 = sabado.                             |
//|   La conversion es `(mql + 6) % 7`. Sin ella, `dow >= 2` estaria |
//|   comparando dias distintos y la salida caeria un dia antes.      |
//|                                                                  |
//| SALIR AL CAMBIAR DE SEMANA ES UNA RED DE SEGURIDAD               |
//|   El fuente cierra en la primera barra de una semana nueva si    |
//|   por lo que sea no se salio antes, y hace `continue`: esa barra |
//|   no evalua entrada.                                              |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpUmbralPct = 0.6334488099371918;   // caida minima de apertura (umbral_pct)
input double   InpTpPct     = 3.998341697025764;    // objetivo de beneficio (tp_pct)
input int      InpDiaSalida = 2;                    // dia que cierra, 0=lunes (dia_salida)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

long   semana_vista     = -1;
double cierre_primera   = 0.0;   // primera barra de la semana en curso
double cierre_anterior  = 0.0;   // primera barra de la semana previa
bool   hay_anterior     = false;

bool   siguiendo    = false;
double precio_ent   = 0.0;
long   semana_ent   = -1;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Ordinal de semana con corte en lunes.                            |
//+------------------------------------------------------------------+
long OrdinalSemana(const datetime t)
  {
   long dias = (long)t / 86400;
   return((dias + 3) / 7);
  }

//+------------------------------------------------------------------+
//| Dia de la semana en la convencion de pandas: 0 = lunes.          |
//+------------------------------------------------------------------+
int DiaPandas(const datetime t)
  {
   MqlDateTime d;
   TimeToStruct(t, d);
   return((d.day_of_week + 6) % 7);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   if(t == 0 || cierre == 0.0)
      return;

   long semana = OrdinalSemana(t);
   int  dia    = DiaPandas(t);

   bool primera_de_semana = (semana != semana_vista);
   if(primera_de_semana)
     {
      cierre_anterior = cierre_primera;
      hay_anterior    = (semana_vista != -1);
      cierre_primera  = cierre;
      semana_vista    = semana;
     }

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      if(semana != semana_ent)
        {
         // Red de seguridad: cambio de semana sin haber salido. El fuente
         // hace `continue`, asi que esta barra no evalua entrada.
         salida = true;
         siguiendo = false;
         semana_ent = -1;
        }
      else
        {
         bool objetivo = (cierre - precio_ent) / precio_ent * 100.0 >= InpTpPct;
         bool dia_de_cierre = dia >= InpDiaSalida;
         if(objetivo || dia_de_cierre)
           {
            salida = true;
            siguiendo = false;
            semana_ent = -1;
           }
        }
     }
   else
     {
      if(primera_de_semana && hay_anterior && cierre_anterior != 0.0)
        {
         double var_pct = (cierre - cierre_anterior) / cierre_anterior * 100.0;
         if(var_pct < -MathAbs(InpUmbralPct))
           {
            entrada = true;
            siguiendo = true;
            precio_ent = cierre;
            semana_ent = semana;
           }
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
