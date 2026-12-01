//+------------------------------------------------------------------+
//| CALE_gdaxi_1h_551634d7.mq5                                       |
//| Port de "Prima de riesgo overnight en el DAX: compra del cierre  |
//| de la sesion de contado europea y venta en la reapertura".        |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| PRIMER PORT CON FILTRO HORARIO, Y LA HORA ES LA DEL DATO         |
//|   El fuente usa `df.index.hour`, y ese indice esta en hora del   |
//|   broker IC Markets, no en UTC. En la etapa 1 el simbolo         |
//|   personalizado se siembra con ESAS marcas de tiempo, asi que    |
//|   `iTime` devuelve exactamente la misma hora y el filtro coincide|
//|   por construccion.                                              |
//|                                                                  |
//|   En la etapa 2, sobre el simbolo real, la hora es la del        |
//|   servidor del broker. Como los datos del repo son de ese mismo  |
//|   broker, deberia alinear — pero es justo el punto donde una     |
//|   estrategia horaria se rompe sin avisar, asi que se mira el     |
//|   numero de operaciones de la etapa 2 antes de darla por buena.  |
//|                                                                  |
//| LA SALIDA BLOQUEA LA ENTRADA EN SU MISMA BARRA                    |
//|   El bucle hace `continue` tras cerrar: en la barra en la que se |
//|   sale NO se vuelve a evaluar la entrada. Sin eso, una barra que |
//|   fuera a la vez hora de apertura y hora de cierre reabriria.     |
//|                                                                  |
//| EL TOPE DE BARRAS ES UNA SALIDA MAS, NO UN STOP                   |
//|   `bars_held >= hold_max` cierra aunque no haya llegado la hora  |
//|   de reapertura. Cubre los festivos, en los que esa hora no      |
//|   aparece en el dato.                                             |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpFiltroTend  = 5;    // media de tendencia (filtro_tendencia)
input int      InpHoraCierre  = 16;   // hora de entrada (hora_cierre)
input int      InpHoraApertura= 10;   // hora de salida (hora_apertura)
input int      InpHoldMax     = 16;   // tope de barras en posicion (hold_max)
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

// La maquina de estados del fuente.
bool siguiendo   = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
//| `df.index.hour` de la barra `desplaz`.                           |
//+------------------------------------------------------------------+
int HoraDeLaBarra(const int desplaz)
  {
   datetime t = iTime(_Symbol, _Period, desplaz);
   if(t == 0) return(-1);
   MqlDateTime d;
   TimeToStruct(t, d);
   return(d.hour);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   int hora = HoraDeLaBarra(1);
   if(hora < 0)
      return;

   double sma;
   bool hay_sma = MediaCierres(1, InpFiltroTend, sma);

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      if(hora == InpHoraApertura || barras_dentro >= InpHoldMax)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }

   // El `continue` del fuente: en la barra en que se sale no se reabre.
   if(!siguiendo && !salida)
     {
      if(hora == InpHoraCierre && hay_sma && cierre > sma)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
