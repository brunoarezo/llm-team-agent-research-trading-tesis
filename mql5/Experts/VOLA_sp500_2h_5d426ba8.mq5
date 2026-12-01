//+------------------------------------------------------------------+
//| VOLA_sp500_2h_5d426ba8.mq5                                       |
//| Port de "Prima de volatilidad en el S&P 500: compra del cierre   |
//| de la barra tras dos expansiones de rango consecutivas con caida |
//| acumulada, salida por tiempo fijo".                               |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA RACHA ES UN CONTADOR CON ESTADO, NO UNA VENTANA               |
//|   `is_expansion.astype(int).groupby((~is_expansion).cumsum())`   |
//|   `.cumsum()` cuenta expansiones CONSECUTIVAS: se reinicia a     |
//|   cero en cuanto una barra no expande. No es "cuantas de las     |
//|   ultimas N", que es como se lee de pasada.                       |
//|                                                                  |
//|   Durante el calentamiento el ratio es NaN, la comparacion da    |
//|   False y la racha queda en cero. Se replica.                     |
//|                                                                  |
//| MISMA COLA DE PENDIENTES QUE LOS OTROS PORTS VOLA                |
//|   Las salidas se calculan por cada entrada CRUDA recorriendo     |
//|   hacia adelante, incluidas las que el motor ignora. Aqui hay    |
//|   1.439 entradas y 620 salidas.                                   |
//|                                                                  |
//| LA SALIDA TEMPRANA ES VOLVER SOBRE LA MEDIA                       |
//|   `close[j] > sma_slow[j]`, evaluado en la barra j y no          |
//|   congelado en la entrada. Como no depende de que entrada sea,   |
//|   se evalua una vez por barra para todas las pendientes.          |
//|                                                                  |
//| EL RETORNO ACUMULADO ES SOBRE n_fast BARRAS, NO SOBRE n_slow     |
//|   `close / close.shift(n_fast) - 1`. Con la ventana lenta el     |
//|   filtro de caida seria mucho mas raro.                           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNFast    = 8;                    // ventana rapida (n_fast)
input int      InpNSlow    = 20;                   // ventana lenta (n_slow)
input double   InpExpRatio = 1.2470661763058692;   // expansion minima (exp_ratio)
input int      InpHoldBars = 17;                   // plazo de la salida (hold_bars)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define MAX_PENDIENTES 64

CTesisArnes arnes;

int  pend_restantes[MAX_PENDIENTES];
bool pend_viva[MAX_PENDIENTES];
int  racha = 0;                       // expansiones consecutivas

int OnInit()
  {
   for(int i = 0; i < MAX_PENDIENTES; i++) pend_viva[i] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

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

   double sma_slow;
   bool hay_sma = MediaCierres(1, InpNSlow, sma_slow);

   // --- 1) resolver la cola ANTES de la entrada de esta barra --------------
   bool vuelve_a_media = hay_sma && cierre > sma_slow;
   bool salida = false;
   for(int i = 0; i < MAX_PENDIENTES; i++)
     {
      if(!pend_viva[i]) continue;
      pend_restantes[i]--;
      if(vuelve_a_media || pend_restantes[i] <= 0)
        {
         salida = true;
         pend_viva[i] = false;
        }
     }

   // --- 2) racha de expansiones -------------------------------------------
   double atr_fast, atr_slow;
   bool hay_fast = MediaTr(1, InpNFast, atr_fast);
   bool hay_slow = MediaTr(1, InpNSlow, atr_slow) && atr_slow != 0.0;

   bool expande = hay_fast && hay_slow && (atr_fast / atr_slow) > InpExpRatio;
   racha = expande ? racha + 1 : 0;

   // --- 3) entrada cruda ---------------------------------------------------
   double previo = iClose(_Symbol, _Period, 1 + InpNFast);
   bool hay_cum = previo != 0.0;
   double cum = hay_cum ? cierre / previo - 1.0 : 0.0;

   bool valido = hay_slow && hay_sma && hay_cum;
   bool entrada = valido && racha >= 2 && cum < 0.0 && cierre < sma_slow;

   if(entrada)
      for(int i = 0; i < MAX_PENDIENTES; i++)
         if(!pend_viva[i])
           {
            pend_viva[i]      = true;
            pend_restantes[i] = InpHoldBars;
            break;
           }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
