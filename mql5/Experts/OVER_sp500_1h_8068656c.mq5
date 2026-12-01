//+------------------------------------------------------------------+
//| OVER_sp500_1h_8068656c.mq5                                       |
//| Port de "Prima de riesgo del cierre semanal en el S&P 500:       |
//| compra del viernes tarde y mantenimiento a la reapertura del     |
//| lunes".                                                           |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL STOP MIRA EL MINIMO DE LA BARRA, NO EL CIERRE                  |
//|   `hit_stop = low_arr[i] < stop_level`. Es el unico port de la   |
//|   tanda cuyo stop se evalua contra el minimo: los demas comparan |
//|   el cierre. Portarlo con el cierre daria menos salidas y mas    |
//|   tardias, porque una mecha que perfora el nivel y se recupera   |
//|   no cerraria.                                                    |
//|                                                                  |
//|   Sigue siendo causal: el minimo de la barra 1 ya ocurrio.        |
//|                                                                  |
//| EL NIVEL DE STOP SE CONGELA AL ENTRAR                             |
//|   `stop_level = entry_price - stop_atr * cur_atr`, con el ATR de |
//|   la barra de entrada. No se recalcula despues.                   |
//|                                                                  |
//| LA SALIDA BLOQUEA LA ENTRADA EN SU MISMA BARRA                    |
//|   El bucle hace `continue` tras cerrar.                           |
//|                                                                  |
//| SI FALTA EL ATR EN LA BARRA DE ENTRADA, NO SE ENTRA               |
//|   El fuente hace `continue` en vez de entrar sin stop.            |
//|                                                                  |
//| `entries` ESTA FILTRADA POR EL ESTADO                             |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaLen     = 241;                 // media de tendencia (ma_len)
input int      InpHoldBars  = 32;                  // plazo maximo (hold_bars)
input double   InpStopAtr   = 3.6493492819446742;  // stop en ATR (stop_atr)
input int      InpAtrLen    = 16;                  // ventana del ATR (atr_len)
input int      InpEntryHour = 12;                  // hora de entrada (entry_hour)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool   siguiendo = false;
int    barras_dentro = 0;
double nivel_stop = 0.0;
bool   hay_stop = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MediaCierres(const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, 1, periodo, c) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

bool MediaTr(const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, 1, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, 1, n, c) != n) return(false);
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

   datetime t = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   double minimo = iLow(_Symbol, _Period, 1);
   if(t == 0 || cierre == 0.0 || minimo == 0.0)
      return;

   MqlDateTime d;
   TimeToStruct(t, d);
   int dow = (d.day_of_week + 6) % 7;      // pandas: 0 = lunes, 4 = viernes

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      // El stop mira el MINIMO de la barra.
      bool salta_stop = hay_stop && minimo < nivel_stop;
      if(salta_stop || barras_dentro >= InpHoldBars)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
         hay_stop = false;
        }
     }

   // El `continue` del fuente: la barra en que se sale no reabre.
   if(!siguiendo && !salida && dow == 4 && d.hour == InpEntryHour)
     {
      double ma, atr;
      bool hay_ma  = MediaCierres(InpMaLen, ma);
      bool hay_atr = MediaTr(InpAtrLen, atr);

      if(hay_ma && cierre > ma && hay_atr)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
         nivel_stop = cierre - InpStopAtr * atr;   // congelado al entrar
         hay_stop = true;
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
