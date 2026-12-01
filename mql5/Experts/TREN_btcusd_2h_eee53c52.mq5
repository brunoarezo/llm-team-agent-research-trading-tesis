//+------------------------------------------------------------------+
//| TREN_btcusd_2h_eee53c52.mq5                                      |
//| Canal de Donchian sobre cierres en btcusd con filtro de tendencia  |
//| (SMA) y de participacion de tics (razon de medias de volumen de    |
//| 5 y 100 barras, fijas). Sale por el canal de salida o por debajo   |
//| de la SMA de tendencia.                                            |
//|                                                                   |
//| LOS DOS CANALES DE DONCHIAN EXCLUYEN LA BARRA ACTUAL, LA SMA Y LAS |
//| MEDIAS DE VOLUMEN NO                                               |
//|   `close.rolling(n).max()/.min()` se calcula y RECIEN DESPUES se   |
//|   aplica `.shift(1)`: la ventana de n barras termina en la barra    |
//|   anterior (desp+1). `trend_sma`, `vol_short` (5) y `vol_long`     |
//|   (100) NO llevan shift: su ventana SI incluye la barra actual.     |
//|                                                                   |
//| 5 Y 100 SON CONSTANTES DEL FUENTE, NO PARAMETROS                   |
//|   El tamano de las dos ventanas de volumen esta fijo en el codigo, |
//|   no en PARAM_SPACE.                                               |
//|                                                                   |
//| SIN ESTADO PROPIO: todo se recalcula con CopyXxx en cada barra,    |
//|   no hace falta Calentar().                                        |
//|                                                                   |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

#define TREN_VOL_CORTO  5
#define TREN_VOL_LARGO  100

input int      InpDonchianEntry = 35;                   // donchian_entry
input int      InpDonchianExit  = 24;                    // donchian_exit
input int      InpTrendMa       = 34;                    // trend_ma
input double   InpVolMult       = 1.068183735585081;     // vol_mult
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool ExtremoCierres(const int desp, const int n, const bool mayor, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double v = c[0];
   for(int k = 1; k < n; k++)
      if(mayor ? (c[k] > v) : (c[k] < v)) v = c[k];
   salida = v;
   return(true);
  }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cl = iClose(_Symbol, _Period, 1);
   if(cl <= 0.0)
      return;

   double donchian_high = 0.0, donchian_low = 0.0, trend_sma = 0.0;
   double vol_short = 0.0, vol_long = 0.0;
   bool hay_dh    = ExtremoCierres(2, InpDonchianEntry, true,  donchian_high);
   bool hay_dl    = ExtremoCierres(2, InpDonchianExit,  false, donchian_low);
   bool hay_sma   = Media(1, InpTrendMa, trend_sma);
   bool hay_vs    = MediaVolumen(1, TREN_VOL_CORTO, vol_short);
   bool hay_vl    = MediaVolumen(1, TREN_VOL_LARGO, vol_long);

   bool hay_ratio = hay_vs && hay_vl && (vol_long > 0.0);
   double vol_ratio = hay_ratio ? vol_short / vol_long : 0.0;

   bool valid_entry = hay_dh && hay_ratio && hay_sma;
   bool valid_exit  = hay_dl && hay_sma;

   bool entrada = valid_entry && (cl > donchian_high) && (vol_ratio > InpVolMult) && (cl > trend_sma);
   bool salida  = valid_exit && ((cl < donchian_low) || (cl < trend_sma));

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
