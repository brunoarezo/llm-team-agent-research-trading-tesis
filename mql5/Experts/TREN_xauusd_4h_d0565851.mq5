//+------------------------------------------------------------------+
//| TREN_xauusd_4h_d0565851.mq5                                      |
//| Port de "Momentum de horizonte largo en oro con cruce de media    |
//| y salida por canal inferior".                                     |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL CRUCE NECESITA LA BARRA ANTERIOR                               |
//|   `cross_up = (close > ma) & (close.shift(1) <= ma.shift(1))`. Se |
//|   evalua la condicion en la barra 1 Y en la 2: mirar solo la 1    |
//|   convertiria un cruce en "estar por encima", que dispara en cada |
//|   barra de la tendencia en vez de una sola vez.                   |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMomPeriod   = 269;  // horizonte del momentum
input int      InpMaPeriod    = 29;   // ventana de la media
input int      InpExitLookback = 14;  // canal inferior de salida
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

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

// `close / close.shift(periodo) - 1` evaluado en la barra `desplaz`.
bool Momentum(const int desplaz, const int periodo, double &salida)
  {
   double ahora  = iClose(_Symbol, _Period, desplaz);
   double antes  = iClose(_Symbol, _Period, desplaz + periodo);
   if(ahora == 0.0 || antes == 0.0)
      return(false);
   salida = ahora / antes - 1.0;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre  = iClose(_Symbol, _Period, 1);
   double cierre2 = iClose(_Symbol, _Period, 2);
   if(cierre == 0.0 || cierre2 == 0.0)
      return;

   double ma, ma2, momentum;
   if(!MediaCierres(1, InpMaPeriod, ma))   return;
   if(!MediaCierres(2, InpMaPeriod, ma2))  return;
   if(!Momentum(1, InpMomPeriod, momentum)) return;

   // Canal inferior con barras PREVIAS a la 1: el `.shift(1)` del fuente.
   double l[];
   if(CopyLow(_Symbol, _Period, 2, InpExitLookback, l) != InpExitLookback)
      return;
   double nivel_salida = l[ArrayMinimum(l)];

   bool cruce_arriba = (cierre > ma) && (cierre2 <= ma2);
   bool entrada = cruce_arriba && (momentum > 0.0);
   bool salida  = (cierre < nivel_salida) || (momentum < 0.0);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
