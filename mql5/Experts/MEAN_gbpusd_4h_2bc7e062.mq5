//+------------------------------------------------------------------+
//| MEAN_gbpusd_4h_2bc7e062.mq5                                      |
//| Port de "Reversion a la media en la libra contra banda de        |
//| desviacion larga con dimensionamiento por volatilidad".           |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA DESVIACION ES LA MUESTRAL, ddof=1                              |
//|   `close.rolling(ma_n).std()` divide entre n-1. Con ddof=0 la    |
//|   banda queda mas estrecha y las entradas se disparan antes.     |
//|   Sobre 145 barras la diferencia es pequeña, pero la entrada     |
//|   exige `close < lower_band` y ahi se decide por margenes finos. |
//|                                                                  |
//| UNA BARRA SIN INDICADORES SE SALTA ENTERA                         |
//|   El bucle hace `continue` si `ma`, `atr` o `lower_band` son     |
//|   NaN: no evalua entrada, no evalua salida, y —lo que importa—   |
//|   NO incrementa `bars_in_trade`. El plazo se congela mientras    |
//|   falta algun indicador, en vez de correr.                        |
//|                                                                  |
//|   Con historia completa no ocurre, pero se replica: es la clase  |
//|   de detalle que solo se nota si algun dia hay un hueco.          |
//|                                                                  |
//| LA ENTRADA PIDE VELA DE ABSORCION                                 |
//|   `close < lower_band AND close > open`. La segunda condicion es |
//|   lo que distingue esta estrategia de una reversion ingenua:     |
//|   no compra la caida, compra el primer cierre alcista bajo la    |
//|   banda.                                                          |
//|                                                                  |
//| EL STOP SE MIDE DESDE EL CIERRE DE LA BARRA DE SEÑAL              |
//|   `entry_price = close[i]`, no el precio de llenado, y la        |
//|   comparacion es `<=`, no `<`.                                    |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, NO ES iATR                 |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaN     = 145;                 // media y desviacion (ma_n)
input double   InpKBanda  = 1.8450424746293363;  // ancho de la banda (k_banda)
input int      InpAtrN    = 21;                  // ventana del ATR (atr_n)
input double   InpStopAtr = 2.02106130450165;    // stop en ATR (stop_atr)
input int      InpHoldMax = 42;                  // plazo maximo (hold_max)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

// La maquina de estados del fuente.
bool   siguiendo      = false;
double precio_entrada = 0.0;
int    barras_dentro  = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Media y desviacion MUESTRAL (ddof=1) de los cierres.             |
//+------------------------------------------------------------------+
bool MediaYDesvio(const int desplaz, const int periodo,
                  double &media, double &desvio)
  {
   if(periodo < 2) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);

   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   media = suma / periodo;

   double s2 = 0.0;
   for(int i = 0; i < periodo; i++)
     {
      double d = c[i] - media;
      s2 += d * d;
     }
   desvio = MathSqrt(s2 / (periodo - 1));   // ddof=1
   return(true);
  }

//+------------------------------------------------------------------+
//| Media simple del True Range. No es iATR (Wilder).                |
//+------------------------------------------------------------------+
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
      double previo = c[k - 1];
      suma += MathMax(h[k] - l[k],
                      MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre   = iClose(_Symbol, _Period, 1);
   double apertura = iOpen(_Symbol, _Period, 1);
   if(cierre == 0.0 || apertura == 0.0)
      return;

   double ma, desvio, atr;
   bool hay_ma  = MediaYDesvio(1, InpMaN, ma, desvio);
   bool hay_atr = MediaTr(1, InpAtrN, atr);

   // El `continue` del fuente: sin los tres indicadores la barra no se
   // evalua y el contador de plazo NO avanza.
   if(!hay_ma || !hay_atr)
      return;

   double banda_baja = ma - InpKBanda * desvio;

   bool entrada = false, salida = false;

   if(!siguiendo)
     {
      // Cierre bajo la banda Y vela de absorcion.
      if(cierre < banda_baja && cierre > apertura)
        {
         entrada = true;
         siguiendo = true;
         precio_entrada = cierre;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      bool vuelve_a_media = cierre > ma;
      bool salta_stop     = cierre <= precio_entrada - InpStopAtr * atr;   // <=, no <
      bool vence_plazo    = barras_dentro >= InpHoldMax;

      if(vuelve_a_media || salta_stop || vence_plazo)
        {
         salida = true;
         siguiendo = false;
         precio_entrada = 0.0;
         barras_dentro = 0;
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
