//+------------------------------------------------------------------+
//| CALE_xbrusd_4h_98e18939.mq5                                      |
//| Arranque de semana debil en el Brent: compra el miercoles si el  |
//| crudo viene cayendo desde el cierre del viernes.                 |
//|                                                                  |
//| LA HORA DE ENTRADA ES UN INDICE, NO UNA HORA                     |
//|   `hora_entrada` NO son las 01:00: es el indice 1 sobre la lista |
//|   ORDENADA de horas que existen en los datos. Con barras de 4h   |
//|   esas horas son 0, 4, 8, 12, 16 y 20, asi que el indice 1 son   |
//|   las 04:00.                                                     |
//|                                                                  |
//|   El propio fuente explica por que: fijar una hora de calendario |
//|   que no este en la rejilla del instrumento da una estrategia    |
//|   que no dispara nunca. El EA reconstruye la lista recorriendo   |
//|   la historia disponible en su primera barra.                    |
//|                                                                  |
//|   Riesgo de la etapa 2: si el broker tiene otra rejilla horaria, |
//|   la lista cambia y el indice apunta a otra hora. Es un resultado|
//|   de la etapa 2, no un defecto del port (decisions/0059).        |
//|                                                                  |
//| LAS SALIDAS SON UNA COPIA DESPLAZADA DE LAS ENTRADAS             |
//|   `exits = entries.shift(hold_bars)`. NO hay maquina de estados: |
//|   cada SENAL de entrada —haya abierto o no— produce una senal de |
//|   salida diez barras despues. Por eso el EA lleva una cola de    |
//|   las ultimas diez senales en vez de un contador de posicion.    |
//|                                                                  |
//| EL CIERRE DEL VIERNES SE PROPAGA, Y EL VIERNES ES EL SUYO        |
//|   `close.where(dow==4).ffill()`: en una barra de viernes vale el |
//|   cierre de ESA barra, no el de la semana anterior. Solo importa |
//|   para el miercoles, pero el acumulador tiene que actualizarse   |
//|   en cada barra de viernes.                                      |
//|                                                                  |
//| EL RETORNO USA EL CIERRE ANTERIOR, NO EL DE LA BARRA             |
//|   `precio_previo = close.shift(1)`: el numerador es el cierre de |
//|   la barra ANTERIOR a la que decide.                             |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada   = 1;                   // hora_entrada (INDICE)
input int      InpHoldBars      = 10;                  // hold_bars
input double   InpUmbralRetorno = 1.3507798084607847;  // umbral_retorno (%)
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

CTesisArnes arnes;

int    hora_objetivo   = -1;
double cierre_viernes  = 0.0;
bool   g_cola[];            // senales de entrada de las ultimas hold_bars barras
int    g_cola_pos = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   ArrayResize(g_cola, InpHoldBars);
   ArrayInitialize(g_cola, false);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Lista ordenada de horas presentes en la historia disponible.
void ResolverHoraObjetivo(void)
  {
   bool visto[24];
   ArrayInitialize(visto, false);
   int total = Bars(_Symbol, _Period) - 1;
   //--- Con pocas barras la rejilla saldria incompleta y el indice apuntaria a
   //--- otra hora PARA SIEMPRE. Sesenta barras de 4h son diez dias: suficiente
   //--- para haber visto las seis horas, y muy anterior al primer miercoles
   //--- operable, que necesita ademas un cierre de viernes previo.
   if(total < 60)
      return;
   for(int s = 1; s <= total; s++)
     {
      MqlDateTime t;
      TimeToStruct(iTime(_Symbol, _Period, s), t);
      visto[t.hour] = true;
     }
   int horas[];
   int n = 0;
   for(int h = 0; h < 24; h++)
      if(visto[h])
        { ArrayResize(horas, n + 1); horas[n] = h; n++; }
   if(n == 0)
      return;
   hora_objetivo = horas[InpHoraEntrada % n];
   PrintFormat("CALE_xbrusd: %d horas en la rejilla, objetivo = %02d:00", n, hora_objetivo);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(hora_objetivo < 0)
     {
      ResolverHoraObjetivo();
      if(hora_objetivo < 0)
         return;
     }

   double cierre  = iClose(_Symbol, _Period, 1);
   double previo  = iClose(_Symbol, _Period, 2);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   //--- `close.where(dow==4).ffill()` es INCLUSIVO: en una barra de viernes ya
   //--- vale su propio cierre. Se actualiza antes de decidir para que sea
   //--- literalmente eso. No cambia ninguna entrada —solo se decide en
   //--- miercoles— pero deja el port identico a la transliteracion validada.
   if(t.day_of_week == 5)
      cierre_viernes = cierre;

   //--- La salida que toca ahora es la senal de hold_bars barras atras.
   bool salida = g_cola[g_cola_pos];

   bool entrada = false;
   if(t.day_of_week == 3 && t.hour == hora_objetivo    // miercoles
      && cierre_viernes > 0.0 && previo > 0.0)
     {
      double retorno = (previo - cierre_viernes) / cierre_viernes * 100.0;
      entrada = (retorno < -MathAbs(InpUmbralRetorno));
     }

   //--- La cola avanza SIEMPRE, opere o no.
   g_cola[g_cola_pos] = entrada;
   g_cola_pos = (g_cola_pos + 1) % InpHoldBars;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
