//+------------------------------------------------------------------+
//| MEAN_sp500_2h_88e77afb.mq5                                       |
//| Port de "Compra del retroceso profundo dentro de tendencia       |
//| alcista de largo plazo en el S&P".                                |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL UMBRAL DE RETROCESO ES UN CUANTIL DE CIERRES, NO UN MINIMO     |
//|   `close.rolling(m).quantile(q)` con q = 0,09: el percentil 9 de  |
//|   los ultimos 40 cierres, interpolado linealmente como en pandas. |
//|   Tomar el minimo daria un umbral mas bajo y casi ninguna entrada.|
//|                                                                  |
//| LAS TRES VENTANAS INCLUYEN LA BARRA QUE DECIDE                    |
//|   Ninguna lleva `.shift(1)`.                                      |
//|                                                                  |
//| LA SALIDA MIRA LA MEDIA CORTA DE HOY, NO LA DE LA ENTRADA         |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNLargo  = 549;                   // media del regimen
input int      InpNCorto  = 36;                    // media de la recuperacion
input int      InpM       = 40;                    // ventana del cuantil
input double   InpQ       = 0.08996417442984064;   // cuantil del retroceso
input int      InpMaxHold = 39;                    // tope de barras
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool en_posicion = false;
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
//| Cuantil con la interpolacion lineal de pandas.                    |
//+------------------------------------------------------------------+
bool CuantilCierres(const int desplaz, const int periodo, const double q, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   ArraySort(c);
   double pos = q * (periodo - 1);
   int    bajo = (int)MathFloor(pos);
   if(bajo >= periodo - 1) { salida = c[periodo - 1]; return(true); }
   salida = c[bajo] + (pos - bajo) * (c[bajo + 1] - c[bajo]);
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double sma_largo, sma_corto, umbral;
   bool hay_largo  = MediaCierres(1, InpNLargo, sma_largo);
   bool hay_corto  = MediaCierres(1, InpNCorto, sma_corto);
   bool hay_umbral = CuantilCierres(1, InpM, InpQ, umbral);

   bool entrada = false;
   bool salida  = false;

   if(en_posicion)
     {
      barras_dentro++;
      bool recuperado = hay_corto && cierre > sma_corto;
      if(recuperado || barras_dentro >= InpMaxHold)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
        }
     }
   else
      if(hay_largo && hay_umbral && cierre > sma_largo && cierre <= umbral)
        {
         entrada = true;
         en_posicion = true;
         barras_dentro = 0;
        }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
