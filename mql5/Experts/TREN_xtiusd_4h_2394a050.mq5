//+------------------------------------------------------------------+
//| TREN_xtiusd_4h_2394a050.mq5                                      |
//| Port de "Momentum time-series de 20 dias muestreado dos veces    |
//| por semana en el crudo WTI".                                      |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| ESTA ESTRATEGIA NO TIENE MAQUINA DE ESTADOS                       |
//|   El fuente devuelve mascaras puras: la entrada esta puesta en    |
//|   TODAS las barras de muestreo con tendencia, no solo en la       |
//|   primera. Quien decide es el motor, que ignora la entrada        |
//|   mientras ya hay posicion. Aqui las condiciones se evaluan igual |
//|   en cada barra y el arnes hace de motor.                         |
//|                                                                  |
//| EL MUESTREO ES LUNES Y JUEVES A LAS 20:00                         |
//|   Ultima barra de 4h del dia en la rejilla 00/04/08/12/16/20.     |
//|   weekday de pandas cuenta lunes=0 y jueves=3; day_of_week de     |
//|   MQL5 cuenta domingo=0, asi que son 1 y 4.                       |
//|                                                                  |
//| LA SALIDA POR STOP NO ESPERA AL MUESTREO                          |
//|   Se evalua en CADA barra; solo la salida por perdida de momento  |
//|   espera al lunes o al jueves.                                    |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNMom         = 122;   // barras del momentum y de la media
input int      InpStopLookback = 17;    // minimo previo que protege
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo)
      return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double cierre_atras = iClose(_Symbol, _Period, 1 + InpNMom);
   if(cierre == 0.0 || cierre_atras == 0.0)
      return;

   double sma;
   bool hay_sma = MediaCierres(1, InpNMom, sma);

   // Minimo de las InpStopLookback barras PREVIAS (excluye la que decide).
   double l[];
   bool hay_stop = (CopyLow(_Symbol, _Period, 2, InpStopLookback, l) == InpStopLookback);
   double nivel_stop = hay_stop ? l[ArrayMinimum(l)] : 0.0;

   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, 1), st);
   bool muestreo = (st.day_of_week == 1 || st.day_of_week == 4) && st.hour == 20;

   double momentum = cierre / cierre_atras - 1.0;
   bool tendencia_ok = hay_sma && momentum > 0.0 && cierre > sma;

   bool entrada = muestreo && tendencia_ok;
   bool salida  = (muestreo && !tendencia_ok) || (hay_stop && cierre < nivel_stop);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
