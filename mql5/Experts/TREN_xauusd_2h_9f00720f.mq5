//+------------------------------------------------------------------+
//| TREN_xauusd_2h_9f00720f.mq5                                      |
//| Port de "Momentum de swing de varias semanas en el oro apoyado   |
//| en dominancia sostenida del rango, con reentrada tras            |
//| consolidacion".                                                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA REENTRADA ES UN CRUCE, Y SE MIRA EN DOS BARRAS                 |
//|   below_pullback.shift(1) & (close > sma_pullback): hace falta    |
//|   que la barra ANTERIOR estuviera por debajo de su media corta y  |
//|   la actual por encima de la SUYA. Son dos medias distintas, cada |
//|   una en su barra; comparar ambas contra la misma media convierte |
//|   el cruce en un nivel.                                           |
//|                                                                  |
//| EL TOPE DE 120 BARRAS ESTA FIJO EN EL FUENTE                      |
//|                                                                  |
//| LA SALIDA POR ATR MIDE EL RETROCESO DESDE EL MAXIMO               |
//|   (running_max - close) >= atr_mult * atr, con el ATR de HOY, no  |
//|   el de la entrada, y el maximo de MAXIMOS desde que abrio.       |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpSmaTrendPeriod    = 303;
input int      InpSlopeLookback     = 33;
input int      InpSmaPullbackPeriod = 37;
input int      InpAtrPeriod         = 53;
input double   InpAtrMult           = 3.9276630663225687;
input string   InpSalida            = "trades_mt5.csv";
input datetime InpDesde             = D'2018.01.01';
input datetime InpHasta             = D'2026.05.09';

// Regla fija de la estrategia, no un parametro libre.
#define TOPE_BARRAS 120

CTesisArnes arnes;

bool   en_posicion = false;
int    barras_dentro = 0;
double maximo_corrido = 0.0;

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

bool AtrSimple(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);
   double suma = 0.0;
   for(int i = 1; i < n; i++)
      suma += MathMax(h[i] - l[i],
                      MathMax(MathAbs(h[i] - c[i-1]), MathAbs(l[i] - c[i-1])));
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double cierre_previo = iClose(_Symbol, _Period, 2);
   double maximo = iHigh(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double sma_tend, sma_tend_atras, sma_pb, sma_pb_previa, atr;
   bool hay_tend  = MediaCierres(1, InpSmaTrendPeriod, sma_tend);
   bool hay_atras = MediaCierres(1 + InpSlopeLookback, InpSmaTrendPeriod, sma_tend_atras);
   bool hay_pb    = MediaCierres(1, InpSmaPullbackPeriod, sma_pb);
   // La media corta de la barra ANTERIOR, para su propia comparacion.
   bool hay_pb_p  = MediaCierres(2, InpSmaPullbackPeriod, sma_pb_previa);
   bool hay_atr   = AtrSimple(1, InpAtrPeriod, atr);

   bool entrada = false;
   bool salida  = false;

   if(en_posicion)
     {
      if(maximo > maximo_corrido)
         maximo_corrido = maximo;
      barras_dentro++;
      bool por_tendencia = hay_tend && cierre < sma_tend;
      bool por_atr       = hay_atr && (maximo_corrido - cierre) >= InpAtrMult * atr;
      bool por_tiempo    = barras_dentro >= TOPE_BARRAS;
      if(por_tendencia || por_atr || por_tiempo)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
         maximo_corrido = 0.0;
        }
     }
   else
     {
      bool tendencia_alcista = hay_tend && hay_atras
                               && (sma_tend - sma_tend_atras) > 0.0
                               && cierre > sma_tend;
      bool cruce_al_alza = hay_pb && hay_pb_p
                           && cierre_previo < sma_pb_previa
                           && cierre > sma_pb;
      if(hay_tend && hay_atr && tendencia_alcista && cruce_al_alza)
        {
         entrada = true;
         en_posicion = true;
         barras_dentro = 0;
         maximo_corrido = maximo;
        }
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
