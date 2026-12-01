//+------------------------------------------------------------------+
//| REVE_sp500_2h_e85640b4.mq5                                       |
//| Port de "Capitulacion de varios dias en S&P 500: provision de    |
//| liquidez a desapalancamiento forzado".                            |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL STOP SE FIJA CON EL ATR DE LA ENTRADA, NO CON EL DE HOY        |
//|   `stop_hit = close < entry_price - stop_atr * entry_atr`, donde  |
//|   `entry_atr` quedo congelado al abrir. Recalcularlo cada barra   |
//|   mueve el stop y cambia todas las salidas.                       |
//|                                                                  |
//| EL TOPE DE BARRAS ES k_bars * 4, NO UN PARAMETRO                  |
//|   Se deriva de `k_bars` dentro del fuente; pasarlo como input     |
//|   aparte permitiria que se desincronizaran.                       |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpKBars     = 6;                    // barras de la caida
input int      InpAtrLen    = 39;                   // ventana del ATR
input double   InpAtrMult   = 1.6078331769388916;   // caida minima en ATR
input int      InpTargetLen = 28;                   // media que sirve de objetivo
input double   InpStopAtr   = 2.4991704481974772;   // stop en ATR de la entrada
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool   en_posicion   = false;
double precio_entrada = 0.0;
double atr_entrada    = 0.0;
int    barras_dentro  = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| ATR: media SIMPLE del True Range de las `periodo` barras que      |
//| terminan en `desplaz`. Nunca iATR, que usa Wilder.                |
//+------------------------------------------------------------------+
bool AtrSimple(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;   // una barra extra para el cierre anterior
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);

   double suma = 0.0;
   for(int i = 1; i < n; i++)
      suma += MathMax(h[i] - l[i],
                      MathMax(MathAbs(h[i] - c[i - 1]), MathAbs(l[i] - c[i - 1])));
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

   double cierre  = iClose(_Symbol, _Period, 1);
   double cierre_previo = iClose(_Symbol, _Period, 2);
   double cierre_k = iClose(_Symbol, _Period, 1 + InpKBars);
   if(cierre == 0.0 || cierre_previo == 0.0 || cierre_k == 0.0)
      return;

   double atr, sma;
   bool hay_atr = AtrSimple(1, InpAtrLen, atr) && atr != 0.0;
   bool hay_sma = MediaCierres(1, InpTargetLen, sma);

   double caida = cierre_k - cierre;          // `close.shift(k) - close`
   int    tope  = InpKBars * 4;               // el fuente lo deriva de k_bars

   bool entrada = false;
   bool salida  = false;

   if(!en_posicion)
     {
      // `valid` del fuente: sin ATR o sin media no hay senal.
      if(hay_atr && hay_sma
         && caida > InpAtrMult * atr    // la caida acumulada es grande
         && cierre > cierre_previo)     // y la ultima barra ya rebota
        {
         entrada = true;
         en_posicion = true;
         precio_entrada = cierre;
         atr_entrada = atr;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      bool objetivo = hay_sma && cierre >= sma;
      bool stop     = cierre < (precio_entrada - InpStopAtr * atr_entrada);
      bool tiempo   = barras_dentro >= tope;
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
