//+------------------------------------------------------------------+
//| TREN_ni225_4h_818d1548.mq5                                       |
//| Port de "Seguimiento de tendencia por doble cruce de medias con  |
//| confirmacion de expansion de rango en el Nikkei".                 |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| ESTE ewm SI ES LA RECURSION SIMPLE                                |
//|   `close.ewm(span=n, adjust=False)`, con alpha = 2/(n+1) y       |
//|   y_0 = x_0. NO es el `adjust=True` de decisions/0101, que es un |
//|   cociente de sumas ponderadas. Aqui la recursion ingenua es la  |
//|   correcta; alli era el error.                                    |
//|                                                                  |
//| PERO ARRASTRA DESDE EL PRIMER DATO, ASI QUE PIDE CALENTAMIENTO   |
//|   Medido sobre esta serie, sembrando la recursion N barras atras:|
//|                                                                  |
//|     cola    error max span 5    error max span 43                |
//|      100          0                18,35   <- puntos de indice   |
//|      300          0                 1,3e-3                       |
//|      600          0                 2,4e-9                       |
//|      900          0                 0                            |
//|                                                                  |
//|   Con 100 barras el error de la lenta son 18 puntos sobre un     |
//|   precio de 28.000: mueve cruces. Se usan 1.000 y el error es    |
//|   exactamente cero en double.                                     |
//|                                                                  |
//| TODAS LAS SEÑALES LLEVAN UN shift EXTRA                           |
//|   `generate_signals` desplaza otra vez lo que ya calculo         |
//|   `indicators`: `cruce_alcista.shift(1)`, `expansion.shift(1)`,  |
//|   `atr.shift(1)`. Asi que la señal de la barra 1 mira el CRUCE   |
//|   de la barra 2, que a su vez compara las barras 2 y 3.           |
//|                                                                  |
//|   Es un desplazamiento doble y es facil portarlo con uno solo.   |
//|                                                                  |
//| SALIDA Y ENTRADA PUEDEN CAER EN LA MISMA BARRA                    |
//|   El bucle evalua la salida y DESPUES la entrada, sin `continue`:|
//|   una barra puede cerrar y reabrir. `entries` ademas se devuelve |
//|   cruda. El motor descarta la barra que trae las dos.             |
//|                                                                  |
//| EL STOP SE MIDE DESDE EL CIERRE DE LA BARRA DE SEÑAL              |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNRapida = 5;                  // EMA rapida (n_rapida)
input int      InpNLenta  = 43;                 // EMA lenta (n_lenta)
input int      InpNAtr    = 23;                 // ventana del ATR (n_atr)
input double   InpKStop   = 1.512264261546279;  // stop en ATR (k_stop)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

// Medido arriba: con 900 el error es cero. 1.000 por margen.
#define COLA_EMA 1000
// Fijo del fuente: `atr.rolling(100)`.
#define VENTANA_ATR_MEDIA 100

CTesisArnes arnes;

bool   siguiendo      = false;
double precio_entrada = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| EMA recursiva (adjust=False), mantenida INCREMENTALMENTE.        |
//|                                                                  |
//| Es lo que hace pandas: sembrar una vez con el primer dato y      |
//| actualizar con cada cierre nuevo. La primera version de este     |
//| port recalculaba 1.000 barras en cada llamada, dos veces por     |
//| barra, y la etapa 1 no llego a producir ni una operacion.        |
//|                                                                  |
//| Se siembra con la historia mas profunda que el terminal          |
//| entregue, hasta COLA_EMA barras. Medido sobre esta serie, con    |
//| 900 el error frente a pandas es cero en double; si el terminal   |
//| da menos, se usa lo que haya y el error queda acotado por la     |
//| tabla de la cabecera.                                             |
//+------------------------------------------------------------------+
double ema_rapida = 0.0, ema_lenta = 0.0;      // valor en la barra 1
double ema_rapida_1 = 0.0, ema_lenta_1 = 0.0;  // valor en la barra 2
double ema_rapida_2 = 0.0, ema_lenta_2 = 0.0;  // valor en la barra 3
bool   ema_sembrada = false;

bool SembrarEma()
  {
   int M = COLA_EMA;
   double c[];
   int got = CopyClose(_Symbol, _Period, 1, M, c);
   if(got <= 3) return(false);          // hacen falta al menos tres barras

   double ar = 2.0 / (InpNRapida + 1.0);
   double al = 2.0 / (InpNLenta  + 1.0);
   double yr = c[0], yl = c[0];         // y_0 = x_0

   for(int k = 1; k < got; k++)
     {
      // Antes de incorporar la barra k se guarda el estado, para tener los
      // valores de las barras 2 y 3 cuando se llegue al final.
      if(k == got - 2) { ema_rapida_2 = yr; ema_lenta_2 = yl; }
      if(k == got - 1) { ema_rapida_1 = yr; ema_lenta_1 = yl; }
      yr = ar * c[k] + (1.0 - ar) * yr;
      yl = al * c[k] + (1.0 - al) * yl;
     }
   ema_rapida = yr; ema_lenta = yl;
   ema_sembrada = true;
   return(true);
  }

void ActualizarEma(const double cierre)
  {
   ema_rapida_2 = ema_rapida_1; ema_lenta_2 = ema_lenta_1;
   ema_rapida_1 = ema_rapida;   ema_lenta_1 = ema_lenta;

   double ar = 2.0 / (InpNRapida + 1.0);
   double al = 2.0 / (InpNLenta  + 1.0);
   ema_rapida = ar * cierre + (1.0 - ar) * ema_rapida;
   ema_lenta  = al * cierre + (1.0 - al) * ema_lenta;
  }

//+------------------------------------------------------------------+
//| ATR en la barra 2 y su media de 100, tambien en la barra 2.      |
//+------------------------------------------------------------------+
bool AtrEn2(double &atr2, double &media100, bool &hay_media)
  {
   int M = VENTANA_ATR_MEDIA + InpNAtr + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 2, M, h) != M) return(false);
   if(CopyLow(_Symbol,   _Period, 2, M, l) != M) return(false);
   if(CopyClose(_Symbol, _Period, 2, M, c) != M) return(false);

   double tr[];
   ArrayResize(tr, M);
   tr[0] = 0.0;
   for(int k = 1; k < M; k++)
     {
      double previo = c[k - 1];
      tr[k] = MathMax(h[k] - l[k],
                      MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }

   // atr en el indice k = media de tr[k-n_atr+1 .. k]; valido desde k = n_atr.
   double suma_media = 0.0;
   int    cuenta     = 0;
   atr2 = 0.0;
   for(int k = M - VENTANA_ATR_MEDIA; k < M; k++)
     {
      if(k < InpNAtr) return(false);
      double s = 0.0;
      for(int j = k - InpNAtr + 1; j <= k; j++) s += tr[j];
      double a = s / InpNAtr;
      suma_media += a;
      cuenta++;
      if(k == M - 1) atr2 = a;          // el indice M-1 es la barra 2
     }
   hay_media = (cuenta == VENTANA_ATR_MEDIA);
   media100  = hay_media ? suma_media / VENTANA_ATR_MEDIA : 0.0;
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

   if(!ema_sembrada)
     {
      if(!SembrarEma()) return;         // aun no hay historia suficiente
     }
   else
      ActualizarEma(cierre);

   // El doble desplazamiento: la señal de la barra 1 mira el cruce de la 2,
   // que compara las barras 2 y 3.
   double r2 = ema_rapida_1, l2 = ema_lenta_1;
   double r3 = ema_rapida_2, l3 = ema_lenta_2;

   bool cruce_alcista = (r2 > l2) && (r3 <= l3);
   bool cruce_bajista = (r2 < l2) && (r3 >= l3);

   double atr2, media100;
   bool hay_media = false;
   bool hay_atr = AtrEn2(atr2, media100, hay_media);
   bool expansion = hay_atr && hay_media && atr2 > media100;

   // `entries` cruda: cruce y expansion, sin mirar si hay posicion.
   bool entrada = cruce_alcista && expansion;

   bool salida = false;

   if(siguiendo)
     {
      bool salta_stop = hay_atr && cierre < precio_entrada - InpKStop * atr2;
      if(cruce_bajista || salta_stop)
        {
         salida = true;
         siguiendo = false;
         precio_entrada = 0.0;
        }
     }

   // Sin `continue`: la entrada se evalua aunque se acabe de salir.
   if(!siguiendo && entrada)
     {
      siguiendo = true;
      precio_entrada = cierre;
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
