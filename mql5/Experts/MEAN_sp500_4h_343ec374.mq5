//+------------------------------------------------------------------+
//| MEAN_sp500_4h_343ec374.mq5                                       |
//| Compra del retroceso a la media rapida dentro de tendencia       |
//| alcista confirmada en el S&P 500 en 4h, con filtro de RSI bajo.  |
//|                                                                  |
//| LA ENTRADA USA LA CONDICION DE LA BARRA ANTERIOR                 |
//|   `if i > 0 and condicion_entrada.iloc[i - 1]`: la senal de      |
//|   entrada en la barra i se decide con cierre, medias y RSI de la |
//|   barra i-1. Por eso la entrada se evalua en el INDICE 2 y la    |
//|   salida (que mira `close.iloc[i]`) en el indice 1.              |
//|                                                                  |
//| EL RSI ES RECURSIVO (adjust=False), NO EL EwmMedia DEL INCLUDE   |
//|   `ewm(alpha=1/n_rsi, min_periods=n_rsi, adjust=False)`: la      |
//|   recursion de Wilder sembrada con la PRIMERA diferencia de la   |
//|   serie y enmascarada hasta tener n_rsi diferencias. No se       |
//|   puede calcular por ventana: se recorre toda la historia        |
//|   disponible (Bars()) en cada barra, como en SEGU_xauusd_4h.     |
//|   Tampoco sirve iRSI, que siembra con media simple.              |
//|                                                                  |
//|   Cuando la media de perdidas es cero el fuente fuerza 100, sin  |
//|   mirar si hubo ganancias.                                       |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: if/else sobre en_posicion.   |
//|   Conflictos segun el .md: 0. Guarda por uniformidad.            |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNLarga    = 229;                 // n_larga
input int      InpNCorta    = 22;                  // n_corta
input int      InpNRsi      = 11;                  // n_rsi
input double   InpUmbralRsi = 42.209213858682645;  // umbral_rsi
input int      InpMaxBarras = 8;                   // max_barras
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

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

//--- RSI con ewm(alpha=1/n, adjust=False, min_periods=n), recorrido
//--- desde la primera barra de la historia hasta la barra `desp`.
bool RsiRecursivo(const int desp, const int n, double &salida)
  {
   int total = Bars(_Symbol, _Period) - desp;   // hasta `desp` inclusive
   if(total < n + 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);

   double a = 1.0 / n;
   double mg = 0.0, mp = 0.0;
   int vistos = 0;
   for(int i = 1; i < total; i++)
     {
      double d = c[i] - c[i - 1];
      double g = (d > 0.0) ?  d : 0.0;
      double p = (d < 0.0) ? -d : 0.0;
      if(vistos == 0) { mg = g; mp = p; }
      else
        {
         mg = a * g + (1.0 - a) * mg;
         mp = a * p + (1.0 - a) * mp;
        }
      vistos++;
     }
   if(vistos < n) return(false);
   if(mp == 0.0) { salida = 100.0; return(true); }
   double rs = mg / mp;
   salida = 100.0 - (100.0 / (1.0 + rs));
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0)
      return;

   //--- Condicion de entrada de la barra ANTERIOR (indice 2).
   bool condicion_prev = false;
   if(c2 > 0.0)
     {
      double larga2 = 0.0, corta2 = 0.0, rsi2 = 0.0;
      bool hay_larga2 = Media(2, InpNLarga, larga2);
      bool hay_corta2 = Media(2, InpNCorta, corta2);
      bool hay_rsi2   = RsiRecursivo(2, InpNRsi, rsi2);
      condicion_prev = hay_larga2 && hay_corta2 && hay_rsi2
                       && c2 > larga2 && c2 < corta2 && rsi2 < InpUmbralRsi;
     }

   //--- Salida con la media corta de la barra ACTUAL (indice 1).
   double corta1 = 0.0;
   bool hay_corta1 = Media(1, InpNCorta, corta1);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(condicion_prev)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      if((hay_corta1 && c1 > corta1) || barras >= InpMaxBarras)
        { salida = true; dentro = false; barras = 0; }
     }

   //--- Conflicto: 0 barras segun el .md. Guarda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
