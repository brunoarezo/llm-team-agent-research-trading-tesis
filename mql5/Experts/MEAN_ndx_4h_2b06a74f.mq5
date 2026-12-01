//+------------------------------------------------------------------+
//| MEAN_ndx_4h_2b06a74f.mq5                                         |
//| Reversion a la media en el Nasdaq tras una caida medida en ATR,  |
//| solo mientras la tendencia larga siga arriba.                    |
//|                                                                  |
//| EL ATR ES DE MEDIA SIMPLE, NO DE WILDER                          |
//|   iATR() de MQL5 suaviza a la Wilder y NUNCA coincide con        |
//|   `tr.rolling(n).mean()`. La diferencia no es pequena: con n=17  |
//|   el ATR de Wilder arrastra ponderaciones de decenas de barras   |
//|   atras. Se calcula a mano.                                      |
//|                                                                  |
//| EL OBJETIVO DE SALIDA SE FIJA AL ENTRAR                          |
//|   `entry_target = close + exit_frac * k_atr * atr` con el ATR de |
//|   LA BARRA DE ENTRADA. Recalcularlo cada barra con el ATR        |
//|   vigente moveria el objetivo con la posicion ya abierta.        |
//|                                                                  |
//| EN LA BARRA DE SALIDA NO SE ENTRA                                |
//|   El fuente usa `if in_position: ... else: ...`, asi que la      |
//|   barra que cierra no puede abrir. El otro port de Nasdaq        |
//|   (541d0572) hace justo lo contrario. Son dos estrategias        |
//|   distintas y no se pueden unificar.                             |
//|                                                                  |
//| LA MEDIA DE TENDENCIA ES DE 50 Y NO SE OPTIMIZA                  |
//|   `_TREND_LEN = 50` esta fuera del PARAM_SPACE a proposito.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNBars     = 12;                  // n_bars
input int      InpAtrLen    = 17;                  // atr_len
input double   InpKAtr      = 0.8027683926885183;  // k_atr
input double   InpExitFrac  = 0.45879688801918217; // exit_frac
input int      InpHoldMax   = 27;                  // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define TREND_LEN 50

CTesisArnes arnes;

bool   dentro   = false;
double objetivo = 0.0;
int    barras   = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en la barra `desp`. Ver la cabecera.
bool AtrSimple(const int desp, const int n, double &salida)
  {
   int total = n + 1;                       // el primer TR necesita su previa
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      if(cierre >= objetivo || barras >= InpHoldMax)
        { salida = true; dentro = false; objetivo = 0.0; barras = 0; }
     }
   else
     {
      double atr = 0.0, sma = 0.0;
      double c[];
      bool hay_atr = AtrSimple(1, InpAtrLen, atr);
      bool hay_sma = (CopyClose(_Symbol, _Period, 1, TREND_LEN, c) == TREND_LEN);
      double previo = iClose(_Symbol, _Period, 1 + InpNBars);
      if(hay_sma)
        {
         double s = 0.0;
         for(int k = 0; k < TREND_LEN; k++) s += c[k];
         sma = s / TREND_LEN;
        }
      if(hay_atr && hay_sma && previo > 0.0
         && (cierre - previo) <= -InpKAtr * atr
         && cierre > sma)
        {
         entrada  = true;
         objetivo = cierre + InpExitFrac * InpKAtr * atr;   // ATR de ESTA barra
         dentro   = true;
         barras   = 0;
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
