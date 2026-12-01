//+------------------------------------------------------------------+
//| BREA_xauusd_1h_75e8752d.mq5                                      |
//| Port de "Ruptura de Donchian intradia en el oro con filtro de    |
//| contraccion previa de rango".                                     |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| AQUI `entries` SI ESTA FILTRADA POR EL ESTADO                     |
//|   El bucle escribe `entries[i] = True` solo cuando entra de      |
//|   verdad, al contrario que VOLA_sp500_1h_25aefcc6, que devuelve  |
//|   la mascara cruda. Dos estrategias del mismo lote y convenciones|
//|   opuestas: hay que mirarlo en cada fuente.                       |
//|                                                                  |
//|   Como entradas y salidas salen del mismo if/else, nunca caen en |
//|   la misma barra y no hace falta la regla de conflicto.           |
//|                                                                  |
//| LA MEDIA DE 100 SE TOMA SOBRE EL ATR YA DESPLAZADO               |
//|   `atr_avg100 = atr.shift(1).rolling(100).mean()`, no            |
//|   `atr.rolling(100).mean().shift(1)`. Dan la misma serie, pero   |
//|   conviene verlo: la comparacion es `atr_prev < ratio *          |
//|   atr_avg100`, o sea el ATR de AYER contra la media de los cien  |
//|   ATR anteriores a hoy. Ni uno solo de los dos usa la barra en   |
//|   curso.                                                          |
//|                                                                  |
//|   En terminos de desplazamiento: `atr_prev` es el ATR de la      |
//|   barra 2, y `atr_avg100` la media de los ATR de las barras 2 a  |
//|   101.                                                            |
//|                                                                  |
//| EL FILTRO ES DE COMPRESION, NO DE EXPANSION                       |
//|   `ratio` vale 0,83 y la condicion es `<`: se compra la ruptura  |
//|   que llega tras un tramo TRANQUILO. Es lo contrario de las      |
//|   VOLA de este mismo lote, que exigen expansion.                  |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, NO ES iATR                 |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpDonN    = 37;                  // canal de ruptura (don_n)
input int      InpAtrN    = 23;                  // ventana del ATR (atr_n)
input double   InpRatio   = 0.8295171238159169;  // umbral de compresion (ratio)
input int      InpExitN   = 26;                  // canal de salida (exit_n)
input int      InpHoldMax = 109;                 // plazo maximo (hold_max)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define VENTANA_MEDIA_ATR 100

CTesisArnes arnes;

bool siguiendo     = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltos(const int desplaz, const int periodo, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desplaz, periodo, h) != periodo) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desplaz, const int periodo, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desplaz, periodo, l) != periodo) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//+------------------------------------------------------------------+
//| ATR de la barra 2 y media de los ATR de las barras 2 a 101.      |
//+------------------------------------------------------------------+
bool AtrPrevioYMedia(double &atr_prev, double &media100)
  {
   int M = VENTANA_MEDIA_ATR + InpAtrN + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 2, M, h) != M) return(false);
   if(CopyLow(_Symbol,   _Period, 2, M, l) != M) return(false);
   if(CopyClose(_Symbol, _Period, 2, M, c) != M) return(false);

   double tr[];
   ArrayResize(tr, M);
   tr[0] = 0.0;
   for(int k = 1; k < M; k++)
     {
      double p = c[k - 1];
      tr[k] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }

   double suma = 0.0;
   atr_prev = 0.0;
   for(int k = M - VENTANA_MEDIA_ATR; k < M; k++)
     {
      if(k < InpAtrN) return(false);
      double s = 0.0;
      for(int j = k - InpAtrN + 1; j <= k; j++) s += tr[j];
      double a = s / InpAtrN;
      suma += a;
      if(k == M - 1) atr_prev = a;        // el indice M-1 es la barra 2
     }
   media100 = suma / VENTANA_MEDIA_ATR;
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

   double canal_alto, canal_bajo, atr_prev, media100;
   // Los dos canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxAltos(2, InpDonN, canal_alto);
   bool hay_bajo = MinBajos(2, InpExitN, canal_bajo);
   bool hay_atr  = AtrPrevioYMedia(atr_prev, media100);

   // Compresion: el ATR de ayer por DEBAJO de la media de los cien previos.
   bool entrada_cruda = hay_alto && hay_atr
                        && cierre > canal_alto
                        && atr_prev < InpRatio * media100;

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      bool sale_canal = hay_bajo && cierre < canal_bajo;
      if(sale_canal || barras_dentro >= InpHoldMax)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }
   else
     {
      if(entrada_cruda)
        {
         entrada = true;            // `entries` filtrada por el estado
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
