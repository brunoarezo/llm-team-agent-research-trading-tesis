//+------------------------------------------------------------------+
//| TREN_sp500_1h_db735c82.mq5                                       |
//| Port de "Continuacion de tendencia en el S&P 500 con filtro de   |
//| whipsaw por retroceso poco profundo y salida por cruce de media".|
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA MASCARA DE ENTRADA ESTA CASI SIEMPRE ENCENDIDA                 |
//|   Medido: 12.594 entradas crudas contra 794 salidas. La          |
//|   condicion —sobre las dos medias y con retroceso somero— se     |
//|   cumple en la mayoria de las barras alcistas, asi que quien     |
//|   decide de verdad es la SALIDA. El motor entra en la primera    |
//|   barra que le pilla plano y ahi se queda hasta que la maquina   |
//|   de estados cierra.                                              |
//|                                                                  |
//|   Conviene tenerlo presente al leer el resultado: no son 12.594  |
//|   oportunidades, son 794 operaciones.                             |
//|                                                                  |
//| EL MAXIMO DEL RETROCESO NO LLEVA shift                            |
//|   `high.rolling(n_fast).max()` INCLUYE la barra que decide, asi  |
//|   que el retroceso se mide contra un maximo que puede ser el de  |
//|   la propia barra. Con `.shift(1)` el filtro seria mas laxo.      |
//|                                                                  |
//| LA SALIDA BLOQUEA LA ENTRADA EN SU MISMA BARRA                    |
//|   El bucle hace `continue` tras cerrar: la barra en la que se    |
//|   sale no vuelve a evaluar la entrada.                            |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, NO ES iATR                 |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNSlow      = 163;                 // media lenta (n_slow)
input int      InpNFast      = 36;                  // media rapida y canal (n_fast)
input int      InpNAtr       = 22;                  // ventana del ATR (n_atr)
input double   InpKPullback  = 1.234456850790619;   // retroceso maximo, en ATR (k_pullback)
input int      InpHoldMax    = 67;                  // plazo maximo (hold_max)
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

bool siguiendo     = false;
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

bool MaxAltos(const int desplaz, const int periodo, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desplaz, periodo, h) != periodo) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MediaTr(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);
   double suma = 0.0;
   for(int k = 1; k < n; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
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

   double sma_slow, sma_fast, maximo, atr;
   bool hay_slow = MediaCierres(1, InpNSlow, sma_slow);
   bool hay_fast = MediaCierres(1, InpNFast, sma_fast);
   // Sin shift: el canal INCLUYE la barra que decide.
   bool hay_max  = MaxAltos(1, InpNFast, maximo);
   bool hay_atr  = MediaTr(1, InpNAtr, atr);

   bool retroceso_somero = hay_max && hay_atr
                           && (maximo - cierre) < InpKPullback * atr;

   bool entrada_cruda = hay_slow && hay_fast
                        && cierre > sma_slow && cierre > sma_fast
                        && retroceso_somero;

   bool bajo_rapida = hay_fast && cierre < sma_fast;

   // La maquina de estados SOLO construye `exits`. `entries` se devuelve
   // cruda, asi que es `entrada_cruda` —y no el estado— lo que ve el motor.
   //
   // La diferencia importa en las barras que traen las dos: el motor las
   // descarta enteras y mantiene la posicion, mientras que la maquina ya se
   // dio por fuera. Los dos estados se separan ahi, igual que en
   // MEAN_sp500_4h_1e45ee09.
   bool salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      if(bajo_rapida || barras_dentro >= InpHoldMax)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }

   // El `continue` del fuente: en la barra en que se sale no se reabre.
   if(!siguiendo && !salida && entrada_cruda)
     {
      siguiendo = true;
      barras_dentro = 0;
     }

   if(entrada_cruda && salida)
      return;                    // el motor descarta la barra entera

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada_cruda)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
