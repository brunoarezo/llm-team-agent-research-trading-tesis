//+------------------------------------------------------------------+
//| MEAN_gdaxi_2h_57073291.mq5                                       |
//| Port de "Reversion de la sobreextension multi-barra del DAX      |
//| frente a su rango de cinco dias".                                 |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA RACHA BAJISTA ES UN CONTADOR QUE SE REINICIA, NO UNA SUMA      |
//|   down_step = close < close.shift(1); bloque = (down_step == 0)   |
//|   .cumsum(); racha = down_step.groupby(bloque).cumsum(). Eso      |
//|   cuenta barras bajistas CONSECUTIVAS: se pone a cero en cuanto   |
//|   una barra cierra al alza. Sumar las bajistas de una ventana     |
//|   fija da otra cosa.                                              |
//|                                                                  |
//| LA POSICION EN EL CANAL INCLUYE LA BARRA QUE DECIDE               |
//|   Y si el rango es cero, pandas lo vuelve NaN y la comparacion    |
//|   resulta falsa: no hay senal.                                    |
//|                                                                  |
//| EL DAX SE LLAMA DE40 EN ESTE BROKER, ni GER40 ni GDAXI.           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNRango  = 21;                    // ventana del canal
input double   InpPctBajo = 0.26784608840646007;   // posicion que exige extremo
input int      InpNRachas = 5;                     // barras bajistas seguidas
input int      InpNMedia  = 21;                    // media de la salida
input int      InpHoldMax = 10;                    // tope de barras
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

// Tope del conteo de racha: mas alla no cambia la decision, porque la
// condicion es >= InpNRachas.
#define TOPE_RACHA 200

CTesisArnes arnes;

bool en_posicion = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Barras bajistas CONSECUTIVAS que terminan en `desplaz`.           |
//+------------------------------------------------------------------+
int RachaBajista(const int desplaz)
  {
   int racha = 0;
   for(int k = desplaz; k < desplaz + TOPE_RACHA; k++)
     {
      double c = iClose(_Symbol, _Period, k);
      double p = iClose(_Symbol, _Period, k + 1);
      if(c == 0.0 || p == 0.0) break;
      if(c < p) racha++;
      else break;
     }
   return(racha);
  }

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
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   // El canal INCLUYE la barra que decide.
   double c[];
   bool hay_canal = (CopyClose(_Symbol, _Period, 1, InpNRango, c) == InpNRango);
   double pos = 0.0;
   bool hay_pos = false;
   if(hay_canal)
     {
      double alto = c[ArrayMaximum(c)];
      double bajo = c[ArrayMinimum(c)];
      double rango = alto - bajo;
      if(rango != 0.0)   // rango cero -> NaN en pandas -> sin senal
        {
         pos = (cierre - bajo) / rango;
         hay_pos = true;
        }
     }

   double media;
   bool hay_media = MediaCierres(1, InpNMedia, media);

   bool entrada_cruda = hay_pos
                        && pos < InpPctBajo
                        && RachaBajista(1) >= InpNRachas;

   bool entrada = false;
   bool salida  = false;

   if(!en_posicion)
     {
      if(entrada_cruda)
        {
         entrada = true;
         en_posicion = true;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      bool por_media  = hay_media && cierre > media;
      bool por_tiempo = barras_dentro >= InpHoldMax;
      if(por_media || por_tiempo)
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
