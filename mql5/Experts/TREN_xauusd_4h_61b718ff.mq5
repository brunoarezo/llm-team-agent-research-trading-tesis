//+------------------------------------------------------------------+
//| TREN_xauusd_4h_61b718ff.mq5                                      |
//| Ruptura del canal de maximos de don_n barras en el oro 4h con    |
//| filtro de volumen de tics; salida por canal de minimos corto o   |
//| por trailing de ATR desde el maximo de la operacion.             |
//|                                                                  |
//| EL TRAILING SIGUE AL MAXIMO DE HIGHS, NO AL DE CIERRES           |
//|   `running_max_high` arranca en el HIGH de la barra de entrada y |
//|   se actualiza con el HIGH de cada barra, ANTES de comprobar la  |
//|   salida. La comparacion se hace contra el CIERRE:               |
//|   `close < running_max_high - stop_atr * atr`.                   |
//|                                                                  |
//| EL ATR ES FIJO DE 14 BARRAS Y ES MEDIA SIMPLE DEL TRUE RANGE     |
//|   `tr.rolling(14).mean()` - no es parametro y no es Wilder. Su   |
//|   ventana INCLUYE la barra que decide.                           |
//|                                                                  |
//| LOS TRES INDICADORES DE ENTRADA EXCLUYEN LA BARRA QUE DECIDE     |
//|   `high.shift(1)`, `low.shift(1)` y `volume.shift(1)` antes de   |
//|   sus ventanas: las tres empiezan en la barra 2. El volumen que  |
//|   se compara es el de la barra 1, que NO entra en su media.      |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN DE LA MISMA MAQUINA DE ESTADOS            |
//|   if/else sobre `in_position`: en la barra de entrada no se      |
//|   evalua la salida. 0 conflictos; la guarda queda igual.         |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonN    = 194;                  // don_n
input double   InpVolMult = 1.0174003762956982;   // vol_mult
input int      InpVolN    = 40;                   // vol_n
input int      InpExitN   = 18;                   // exit_n
input double   InpStopAtr = 1.0112684512880612;   // stop_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_N 14

CTesisArnes arnes;

bool   dentro = false;
double maximo = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- Media SIMPLE del True Range de `n` barras terminando en `desp`.
//--- Necesita n+1 barras: la mas antigua solo aporta su cierre previo.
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
   double h1 = iHigh(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;
   double volumen = (double)iVolume(_Symbol, _Period, 1);

   double canal_alto = 0.0, canal_bajo = 0.0, vol_media = 0.0, atr = 0.0;
   bool hay_alto = MaxAltos(2, InpDonN, canal_alto);
   bool hay_bajo = MinBajos(2, InpExitN, canal_bajo);
   bool hay_vol  = MediaVolumen(2, InpVolN, vol_media);
   bool hay_atr  = AtrMedia(1, ATR_N, atr);

   bool cruda = hay_alto && hay_vol
                && (c1 > canal_alto)
                && (volumen > InpVolMult * vol_media);

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda)
        { entrada = true; dentro = true; maximo = h1; }
     }
   else
     {
      if(h1 > maximo) maximo = h1;
      bool canal    = hay_bajo && (c1 < canal_bajo);
      bool trailing = hay_atr  && (c1 < maximo - InpStopAtr * atr);
      if(canal || trailing)
        { salida = true; dentro = false; maximo = 0.0; }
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
