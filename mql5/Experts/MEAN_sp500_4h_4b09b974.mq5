//+------------------------------------------------------------------+
//| MEAN_sp500_4h_4b09b974.mq5                                       |
//| Compra de la caida del S&P solo cuando la tendencia larga sigue  |
//| intacta.                                                         |
//|                                                                  |
//| LA BANDA ESCALA LA VOLATILIDAD POR EL *CIERRE*, NO POR LA MEDIA  |
//|   `lower = sma_corta - k * vol * close`. Es la cuarta variante   |
//|   distinta de "banda inferior" entre las cinco de esta familia:  |
//|                                                                  |
//|     eurgbp d95758f6   desviacion de RETORNOS x la MEDIA          |
//|     ndx 2h cd77dbe9   desviacion de CIERRES, sin escalar         |
//|     ndx 4h 64012e80   desviacion de RETORNOS x la MEDIA          |
//|     ndx 4h 6c0c90e3   ATR                                        |
//|     sp500  4b09b974   desviacion de RETORNOS x el CIERRE  <-     |
//|                                                                  |
//|   Las cinco se llaman igual y ninguna da error si se confunde.   |
//|                                                                  |
//| LA VENTANA DE RETORNOS NECESITA UNA BARRA MAS: el primer retorno |
//| de pandas es NaN, asi que rolling(26) exige 27 cierres.          |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: el fuente usa if/else.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaCorta = 26;                 // ma_corta
input int      InpMaLarga = 253;                // ma_larga
input int      InpVolN    = 26;                 // vol_n
input double   InpK       = 1.2108281229434597; // k
input int      InpHoldMax = 24;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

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

//--- Desviacion ddof=1 de los RETORNOS de `n` barras terminando en `desp`.
//--- Hacen falta n+1 cierres: el primer retorno de pandas es NaN.
bool DesvRetornos(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0) return(false);
      r[k - 1] = c[k] / c[k - 1] - 1.0;
     }
   double s = 0.0;
   for(int k = 0; k < n; k++) s += r[k];
   double m = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - m) * (r[k] - m);
   salida = MathSqrt(sc / (n - 1));
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double corta = 0.0, larga = 0.0, vol = 0.0;
   bool hay_corta = Media(1, InpMaCorta, corta);
   bool hay_larga = Media(1, InpMaLarga, larga);
   bool hay_vol   = DesvRetornos(1, InpVolN, vol);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(hay_corta && hay_larga && hay_vol)
        {
         //--- Escalada por el CIERRE. Ver la cabecera.
         double banda = corta - InpK * vol * cierre;
         if(cierre < banda && cierre > larga)
           { entrada = true; dentro = true; barras = 0; }
        }
     }
   else
     {
      barras++;
      if((hay_corta && cierre > corta) || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
