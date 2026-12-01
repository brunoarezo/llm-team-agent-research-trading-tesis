//+------------------------------------------------------------------+
//| OVER_eurusd_1h_8df36db6.mq5                                      |
//| Sobrenoche en el euro: compra al cierre americano si la sesion   |
//| diurna vino floja, y suelta en la apertura europea.              |
//|                                                                  |
//| LA HORA ES LA DE LA BARRA, NO LA DEL RELOJ DEL SERVIDOR          |
//|   El fuente lee `df.index.hour` de NUESTRO indice, en UTC. El    |
//|   EA lee `iTime()` de la barra, que en la etapa 1 es la misma    |
//|   marca sembrada. En la etapa 2 es la hora del SERVIDOR del      |
//|   broker, que no tiene por que ser UTC: si difiere, la           |
//|   estrategia opera otras barras. Es una divergencia de la etapa  |
//|   2 —un resultado, no un defecto del port (decisions/0059)—, y   |
//|   de la familia que ya produjo la 0109.                          |
//|                                                                  |
//| EL RETORNO DIURNO ARRASTRA EL ULTIMO PRECIO DE APERTURA          |
//|   `session_open_price` es el cierre de la ultima barra de        |
//|   hora_apertura, propagado hacia adelante. En la propia barra de |
//|   apertura ya vale su cierre, asi que el retorno de esa barra es |
//|   exactamente cero.                                              |
//|                                                                  |
//| EL PLAZO SOLO SE MIRA SI NO ES BARRA DE APERTURA                 |
//|   El fuente escribe `elif (i - entry_i) >= hold_max`. Con un     |
//|   `if` suelto, una barra de apertura que ademas agote el plazo   |
//|   contaria dos veces.                                            |
//|                                                                  |
//| SE EXCLUYE EL VIERNES                                            |
//|   `weekday != 4`, para no cruzar el hueco del fin de semana.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraCierre   = 23;                      // hora_cierre
input int      InpHoraApertura = 9;                       // hora_apertura
input double   InpRetMax       = -0.0003466095571884373;  // ret_max
input int      InpHoldMax      = 8;                       // hold_max
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnes arnes;

bool   dentro           = false;
int    barras           = 0;
double precio_apertura  = 0.0;   // ultimo cierre en la barra de hora_apertura

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   //--- ffill: se actualiza EN la barra de apertura, antes de usarse.
   if(t.hour == InpHoraApertura)
      precio_apertura = cierre;

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(precio_apertura > 0.0)
        {
         double retorno = cierre / precio_apertura - 1.0;
         if(t.hour == InpHoraCierre && t.day_of_week != 5 && retorno < InpRetMax)
           { entrada = true; dentro = true; barras = 0; }
        }
     }
   else
     {
      barras++;
      //--- `elif` del fuente: el plazo solo cuenta si no es barra de apertura.
      if(t.hour == InpHoraApertura)
        { salida = true; dentro = false; barras = 0; }
      else if(barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
