//+------------------------------------------------------------------+
//| TREN_xauusd_4h_7b56c049.mq5                                      |
//| Ruptura del canal de cierres en el oro con participacion de      |
//| volumen y filtro de media 100; salida por plazo fijo, por la     |
//| media 100 o por stop de ATR fijado en la entrada.                |
//|                                                                  |
//| EL CANAL VA DESPLAZADO, LAS MEDIAS Y EL ATR NO                   |
//|   `close.shift(1).rolling(canal_bars).max()` se lee desde la     |
//|   barra 2. Las medias de volumen, la media 100 y el ATR 14       |
//|   incluyen la barra 1.                                           |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICKS                                        |
//|   El sembrado pone el volumen del parquet en la primera M1 de    |
//|   cada barra y ceros en las otras tres, asi que el volumen de    |
//|   ticks de la barra es el del parquet (entero en los datos).     |
//|   Mismo patron que TREN_xauusd_4h_80e6d1ba.                      |
//|                                                                  |
//| EL STOP DE ATR SE FIJA UNA VEZ, EN LA BARRA DE ENTRADA           |
//|   `entry_price - k_stop * entry_atr`, con el cierre y el ATR 14  |
//|   (media SIMPLE del TR, nunca iATR) de esa barra. La media 100 y |
//|   el ATR 14 son constantes del fuente, no parametros.            |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES LA DEL FUENTE                           |
//|   Entradas y salidas alternan y coinciden con el motor.          |
//|   `barras` sube en cada barra dentro, `>= hold_bars` sale.       |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0. Primera entrada  |
//| de Python el 2018-09-06, despues del arranque: sin Calentar().   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCanalBars = 22;                  // canal_bars
input int      InpHoldBars  = 27;                  // hold_bars
input int      InpVolFast   = 12;                  // vol_fast
input int      InpVolSlow   = 48;                  // vol_slow
input double   InpKStop     = 2.991767080077835;   // k_stop
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define MA_N  100
#define ATR_N 14

CTesisArnes arnes;

bool   dentro         = false;
int    barras         = 0;
double precio_entrada = 0.0;
double atr_entrada    = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Maximo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- Media simple de `n` volumenes de ticks terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE de `n` barras terminando en `desp` (sin desplazar).
bool AtrSimpleAqui(const int desp, const int n, double &salida)
  {
   int total = n + 1;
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

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal = 0.0, vf = 0.0, vs = 0.0, ma = 0.0, atr = 0.0;
   bool hay_canal = MaxCierres(2, InpCanalBars, canal);
   bool hay_vf    = MediaVolumen(1, InpVolFast, vf);
   bool hay_vs    = MediaVolumen(1, InpVolSlow, vs);
   bool hay_ma    = Media(1, MA_N, ma);
   bool hay_atr   = AtrSimpleAqui(1, ATR_N, atr);

   bool cruda = hay_canal && (c1 > canal)
                && hay_vf && hay_vs && (vf > vs)
                && hay_ma && (c1 > ma);

   //--- Maquina de estados del Python.
   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cruda && hay_ma && hay_atr)
        {
         entrada = true; dentro = true; barras = 0;
         precio_entrada = c1; atr_entrada = atr;
        }
     }
   else
     {
      barras++;
      bool stop_tendencia = hay_ma && (c1 < ma);
      bool stop_atr       = (c1 < precio_entrada - InpKStop * atr_entrada);
      bool plazo          = (barras >= InpHoldBars);
      if(stop_tendencia || stop_atr || plazo)
        {
         salida = true; dentro = false; barras = 0;
         precio_entrada = 0.0; atr_entrada = 0.0;
        }
     }

   //--- Conflicto: 0 barras en el fuente. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
