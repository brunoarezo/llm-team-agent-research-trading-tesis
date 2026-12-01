//+------------------------------------------------------------------+
//| CALE_sp500_4h_791d366d.mq5                                       |
//| Prima de "semana" artificial en sp500 4h: la semana es un bloque |
//| fijo de bars_per_week barras contadas desde el INICIO de la      |
//| historia, no una semana calendario. Compra la primera barra del  |
//| bloque si el bloque anterior cerro con retorno negativo; suelta  |
//| al recuperar el cierre del bloque previo o a hold_bars barras.   |
//|                                                                  |
//| LA SEMANA SE CUENTA DESDE LA BARRA 0 DEL DATAFRAME, NO DEL       |
//| CALENDARIO                                                        |
//|   week_id = posicion_absoluta // bars_per_week. La posicion       |
//|   absoluta de la barra que decide se obtiene como                |
//|   Bars(_Symbol,_Period) - 1 - desp: el total de barras disponible |
//|   menos el desplazamiento desde la mas reciente. Esto asume que  |
//|   la siembra replica el dataframe de Python sin barras de mas ni |
//|   de menos al principio (la misma premisa que usa la etapa 1 del |
//|   arnes para todo).                                               |
//|                                                                  |
//| COMO LOS BLOQUES SON DE TAMANO FIJO, EL CIERRE DEL BLOQUE PREVIO  |
//| ES SIEMPRE EL DE LA BARRA INMEDIATAMENTE ANTERIOR                 |
//|   week_start_close[i] = close[i] (si i es arranque de bloque);    |
//|   prev_week_close[i] = close de la ULTIMA barra del bloque        |
//|   anterior = close[i-1], es decir close(desp+1) en este port: no  |
//|   hace falta agrupar, la frontera de bloque ya lo dice.           |
//|                                                                  |
//| EL OBJETIVO DE SALIDA (target_close) SE CONGELA EN LA ENTRADA Y   |
//| LA BUSQUEDA HACIA ADELANTE DEL FUENTE ES, PARA UN EA EN VIVO, UN  |
//| SEGUIMIENTO BARRA A BARRA HASTA hold_bars.                         |
//|                                                                  |
//| NO HACE FALTA Calentar(): el estado es el de una operacion        |
//| abierta (objetivo, barras desde la entrada), no un buffer que se  |
//| llena "al pasar"; arranca plano igual que el motor de Python, y   |
//| la deteccion de arranque de bloque es puramente posicional        |
//| (sin estado) en cada barra.                                       |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpHoldBars    = 5;    // hold_bars
input int      InpBarsPerWeek = 27;   // bars_per_week
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_pos    = false;
double g_objetivo  = 0.0;
int    g_barras    = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Posicion absoluta (desde la barra mas vieja disponible = 0) de la
//--- barra cerrada `desp`.
int PosicionAbsoluta(const int desp)
  {
   int total = Bars(_Symbol, _Period);
   return(total - 1 - desp);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0) return;

   bool entrada = false, salida = false;

   if(!g_en_pos)
     {
      int pos = PosicionAbsoluta(1);
      if(InpBarsPerWeek > 0 && (pos % InpBarsPerWeek) == 0 && pos > 0)
        {
         double cPrev = iClose(_Symbol, _Period, 2);    // cierre del bloque anterior
         if(cPrev > 0.0)
           {
            double retornoPrev = c1 / cPrev - 1.0;
            if(retornoPrev < 0.0)
              {
               entrada    = true;
               g_en_pos   = true;
               g_objetivo = cPrev;
               g_barras   = 0;
              }
           }
        }
     }
   else
     {
      g_barras++;
      bool recuperado = (c1 > g_objetivo);
      if(recuperado || g_barras >= InpHoldBars)
        {
         salida   = true;
         g_en_pos = false;
        }
     }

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
