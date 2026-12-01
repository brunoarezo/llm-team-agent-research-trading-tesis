//+------------------------------------------------------------------+
//| MEAN_ndx_30min_651d4a8c.mq5                                      |
//| Port de "Reversion de la extension de banda inferior en el       |
//| Nasdaq 100 intradia".                                             |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA VENTANA HORARIA SE MIDE SOBRE LA BARRA DE LA SENAL             |
//|   `df.index.hour + df.index.minute/60` es la hora de APERTURA de  |
//|   la barra que decide, no la de la barra en que se ejecuta. En    |
//|   MQL5 eso es `iTime(_Symbol,_Period,1)`, y el limite superior es |
//|   estricto: `< 16.0` deja fuera la barra de las 16:00.            |
//|                                                                  |
//| EL STOP SE CONGELA CON EL ATR DE LA ENTRADA                       |
//|   Y si ese ATR era NaN, el fuente lo trata como cero, con lo que  |
//|   el stop queda en el propio precio de entrada.                   |
//|                                                                  |
//| EL OBJETIVO USA LA MEDIA DE HOY, NO LA DE LA ENTRADA              |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpSmaPeriod = 37;                    // media de la banda
input int      InpAtrPeriod = 28;                    // ventana del ATR
input double   InpKAtr      = 2.5820470949239884;    // ancho de la banda
input double   InpStopKAtr  = 1.3703826035047848;    // stop en ATR de la entrada
input int      InpMaxBars   = 18;                    // tope de barras en posicion
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool   en_posicion    = false;
double precio_stop    = 0.0;
int    barras_dentro  = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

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
   double minimo = iLow(_Symbol,   _Period, 1);
   if(cierre == 0.0)
      return;

   double sma, atr;
   bool hay_sma = MediaCierres(1, InpSmaPeriod, sma);
   bool hay_atr = AtrSimple(1, InpAtrPeriod, atr);

   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, 1), st);
   double hora = st.hour + st.min / 60.0;
   bool en_sesion = (hora >= 9.5 && hora < 16.0);

   bool entrada = false;
   bool salida  = false;

   if(!en_posicion)
     {
      // `valid` del fuente: sin media o sin ATR no hay banda y no hay senal.
      if(hay_sma && hay_atr && en_sesion
         && cierre < (sma - InpKAtr * atr)   // por debajo de la banda
         && cierre > minimo)                 // y la barra rechazo su minimo
        {
         entrada = true;
         en_posicion = true;
         precio_stop = cierre - InpStopKAtr * atr;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      bool objetivo = hay_sma && cierre > sma;
      bool stop     = cierre < precio_stop;
      bool tiempo   = barras_dentro >= InpMaxBars;
      if(objetivo || stop || tiempo)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
        }
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
