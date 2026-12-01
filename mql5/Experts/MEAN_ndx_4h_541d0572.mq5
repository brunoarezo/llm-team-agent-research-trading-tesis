//+------------------------------------------------------------------+
//| MEAN_ndx_4h_541d0572.mq5                                         |
//| Compra del Nasdaq bajo la banda inferior, solo con la media      |
//| larga en pendiente positiva.                                     |
//|                                                                  |
//| AQUI SI SE ENTRA EN LA BARRA DE SALIDA                           |
//|   El fuente comprueba la salida y DESPUES, sin `elif`, la        |
//|   entrada: `if not in_position and entries_arr[i]`. Una barra    |
//|   que cierra puede abrir otra vez en el acto.                    |
//|                                                                  |
//|   El otro port de Nasdaq (2b06a74f) usa if/else y NO puede. Son  |
//|   dos estrategias distintas del mismo instrumento y el mismo     |
//|   timeframe: copiar la estructura de una en la otra pasa         |
//|   desapercibido y cambia el conteo de operaciones.               |
//|                                                                  |
//| `entries` SE DEVUELVE EN CRUDO                                   |
//|   La serie de entradas se calcula vectorialmente ANTES del       |
//|   bucle, asi que incluye senales que caen estando dentro. El     |
//|   motor las ignora, y el arnes tambien.                          |
//|                                                                  |
//| std() ES ddof=1                                                  |
//|   `close.rolling(sma_short).std()` divide por n-1, no por n.     |
//|                                                                  |
//| LA PENDIENTE COMPARA LA MEDIA LARGA CONSIGO MISMA                |
//|   `sma_long > sma_long.shift(slope_n)`: hacen falta DOS medias   |
//|   de 248 barras, la de la barra 1 y la de 38 barras antes.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpSmaLong  = 248;                 // sma_long
input int      InpSmaShort = 34;                  // sma_short
input int      InpSlopeN   = 38;                  // slope_n
input double   InpK        = 1.628923460062266;   // k
input int      InpHoldMax  = 12;                  // hold_max
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Media y desviacion ddof=1 de `n` cierres terminando en `desp`.
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   media = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (c[k] - media) * (c[k] - media);
   desv = MathSqrt(sc / (n - 1));           // ddof=1
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double larga = 0.0, larga_prev = 0.0, corta = 0.0, desv = 0.0;
   bool hay = Media(1, InpSmaLong, larga)
              && Media(1 + InpSlopeN, InpSmaLong, larga_prev)
              && MediaYDesv(1, InpSmaShort, corta, desv);

   //--- Entrada CRUDA: no se filtra por posicion, como el fuente.
   bool entrada = hay && (larga > larga_prev)
                  && (cierre < corta - InpK * desv);

   bool salida = false;
   if(dentro)
     {
      barras++;
      bool vuelve = hay && (cierre > corta);
      if(vuelve || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }
   //--- Sin `else`: la barra que cierra puede volver a abrir. Ver la cabecera.
   if(!dentro && entrada)
     { dentro = true; barras = 0; }

   //--- CONFLICTO: entrada y salida en la MISMA barra. Pasa 25 veces en las
   //--- 12.812, y `from_signals` se llama sin `conflict_mode`. Medido sobre
   //--- las 25: el motor NO abre ni cierra en ninguna, asi que aqui tampoco.
   //---
   //--- La maquina de estados de arriba SI las procesa —sale y vuelve a
   //--- entrar—, igual que el fuente. Los dos estados divergen a proposito:
   //--- el del EA reproduce las SENALES y el del arnes, las posiciones.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
