//+------------------------------------------------------------------+
//| MEAN_eurgbp_4h_d95758f6.mq5                                      |
//| Reversion de la sobreventa de dos barras en el euro-libra contra |
//| su propia banda de volatilidad.                                  |
//|                                                                  |
//| LA BANDA MEZCLA DOS UNIDADES A PROPOSITO                         |
//|   `lower = ma - k * ret_std * ma`: la desviacion es de los       |
//|   RETORNOS —un porcentaje— y se escala al precio multiplicando   |
//|   por la media. NO es la desviacion de los cierres.              |
//|                                                                  |
//|   Su hermana `MEAN_ndx_2h_cd77dbe9` usa justo la otra: la        |
//|   desviacion de los CIERRES, sin escalar. Las dos se llaman      |
//|   "banda inferior" y dan numeros distintos; confundirlas no da   |
//|   error, da otra estrategia.                                     |
//|                                                                  |
//| LA VENTANA DE RETORNOS NECESITA UNA BARRA MAS                    |
//|   El primer retorno de pandas es NaN, asi que `rolling(25)` de   |
//|   retornos exige 26 cierres. Pedir 25 adelanta la primera senal. |
//|                                                                  |
//| DOS CIERRES A LA BAJA, NO UNO: close < close[-1] < close[-2].    |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR: el fuente usa if/else.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNMa     = 25;                 // n_ma
input double   InpKBand   = 2.115033855708633;  // k_band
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

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   double c3 = iClose(_Symbol, _Period, 3);
   if(c1 <= 0.0 || c2 <= 0.0 || c3 <= 0.0)
      return;

   double media = 0.0, sr = 0.0;
   bool hay_media = Media(1, InpNMa, media);
   bool hay_sr    = DesvRetornos(1, InpNMa, sr);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(hay_media && hay_sr)
        {
         double banda = media - InpKBand * sr * media;
         if(c1 < c2 && c2 < c3 && c1 < banda)
           { entrada = true; dentro = true; barras = 0; }
        }
     }
   else
     {
      barras++;
      if((hay_media && c1 > media) || barras >= InpHoldMax)
        { salida = true; dentro = false; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
