//+------------------------------------------------------------------+
//| TREN_btcusd_2h_5f9c32d9.mq5                                      |
//| Ruptura del maximo de cierres de `lookback` barras en btcusd, con  |
//| filtro de tendencia (SMA ma_n) y de actividad de tics por encima   |
//| de su propia media. Sale bajo la media de salida o bajo el minimo  |
//| de cierres de `lookback` barras.                                   |
//|                                                                   |
//| EL CANAL DE RUPTURA EXCLUYE LA BARRA ACTUAL, LA TENDENCIA Y EL     |
//| VOLUMEN NO                                                         |
//|   `close.shift(1).rolling(lookback).max()/.min()` termina en la    |
//|   barra ANTERIOR (desp+1). `ma_trend` y `vol_avg` son                |
//|   `close.rolling(ma_n).mean()` / `volume.rolling(ma_n).mean()`      |
//|   SIN shift: su ventana SI incluye la barra actual.                |
//|                                                                   |
//| SIN ESTADO PROPIO: todo se recalcula con CopyXxx en cada barra,    |
//|   no hace falta Calentar().                                        |
//|                                                                   |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpLookback = 36;                   // lookback
input int      InpMaN      = 10;                    // ma_n
input double   InpVolMult  = 1.4591429675333274;    // vol_mult
input int      InpExitMa   = 30;                    // exit_ma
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
   long   vol = iVolume(_Symbol, _Period, 1);
   if(cl <= 0.0)
      return;

   double prev_max = 0.0, prev_min = 0.0, ma_trend = 0.0, vol_avg = 0.0, exit_ma_line = 0.0;
   bool hay_max = ExtremoCierres(2, InpLookback, true,  prev_max);
   bool hay_min = ExtremoCierres(2, InpLookback, false, prev_min);
   bool hay_ma  = Media(1, InpMaN, ma_trend);
   bool hay_vol = MediaVolumen(1, InpMaN, vol_avg);
   bool hay_exitma = Media(1, InpExitMa, exit_ma_line);

   bool breakout      = hay_max && (cl > prev_max);
   bool above_trend   = hay_ma && (cl > ma_trend);
   bool high_activity = hay_vol && (vol_avg > 0.0) && ((double)vol / vol_avg > InpVolMult);
   bool entrada = breakout && above_trend && high_activity;

   bool below_exit_ma   = hay_exitma && (cl < exit_ma_line);
   bool below_prev_min   = hay_min && (cl < prev_min);
   bool salida = below_exit_ma || below_prev_min;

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
