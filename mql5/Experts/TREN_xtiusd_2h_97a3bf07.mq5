//+------------------------------------------------------------------+
//| TREN_xtiusd_2h_97a3bf07.mq5                                      |
//| Compra del retroceso hacia la media corta en el crudo 2h con la  |
//| estructura alcista intacta; salida por objetivo sobre la media   |
//| corta, por perdida de la media larga o por plazo maximo.         |
//|                                                                  |
//| LA PENDIENTE SE MIDE A ma_larga BARRAS, NO A UN LAG PROPIO       |
//|   `ma_larga_serie.shift(ma_larga)`: el desplazamiento es el      |
//|   MISMO numero que la longitud de la media (200). Hacen falta    |
//|   400 cierres para que la condicion exista.                      |
//|                                                                  |
//| EL TOQUE SE MIDE CON EL MINIMO Y SE CONFIRMA CON EL CIERRE       |
//|   `(low <= ma_corta - k_atr*atr) & (close < ma_corta)`: el       |
//|   primero con `<=` sobre el LOW, el segundo con `<` sobre el     |
//|   cierre. Los dos sobre la misma barra 1.                        |
//|                                                                  |
//| EL OBJETIVO ESTA A MEDIO k_atr, NO A UNO                         |
//|   `ma_corta + 0.5 * k_atr * atr`. La salida por objetivo es      |
//|   estricta (`close >`).                                          |
//|                                                                  |
//| EL PLAZO SE CUENTA EN LA RAMA "EN POSICION"                      |
//|   `bars_in_trade` arranca en 0 en la entrada, sube ANTES de      |
//|   comprobar la salida y sale con `>=`: con hold_max=30 la salida |
//|   por tiempo cae 30 barras despues. En la barra de entrada NO se |
//|   evalua la salida (if/else): 0 conflictos.                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaLarga = 200;                  // ma_larga
input int      InpMaCorta = 35;                   // ma_corta
input int      InpAtrN    = 30;                   // atr_n
input double   InpKAtr    = 1.7333390951097738;   // k_atr
input int      InpHoldMax = 30;                   // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Media SIMPLE del True Range de `n` barras terminando en `desp`.
bool AtrMedia(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double s = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      s += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double larga = 0.0, larga_prev = 0.0, corta = 0.0, atr = 0.0;
   bool hay_larga = Media(1, InpMaLarga, larga);
   bool hay_prev  = Media(1 + InpMaLarga, InpMaLarga, larga_prev);
   bool hay_corta = Media(1, InpMaCorta, corta);
   bool hay_atr   = AtrMedia(1, InpAtrN, atr);

   bool estructura = hay_larga && hay_prev && (c1 > larga) && (larga > larga_prev);

   bool hay_nivel = hay_corta && hay_atr;
   double nivel    = hay_nivel ? corta - InpKAtr * atr : 0.0;
   double objetivo = hay_nivel ? corta + 0.5 * InpKAtr * atr : 0.0;

   bool toque = hay_nivel && (l1 <= nivel) && (c1 < corta);

   bool cruda = estructura && toque;

   bool sale_objetivo = hay_nivel && (c1 > objetivo);
   bool sale_invalida = hay_larga && (c1 < larga);
   bool salida_cruda  = sale_objetivo || sale_invalida;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      if(salida_cruda || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
