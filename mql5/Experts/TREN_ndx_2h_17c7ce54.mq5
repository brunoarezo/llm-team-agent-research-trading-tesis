//+------------------------------------------------------------------+
//| TREN_ndx_2h_17c7ce54.mq5                                         |
//| Port de "Posicion del cierre en el rango con filtro de tendencia" |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL RANGO INCLUYE LA BARRA ACTUAL                                  |
//|   `high.rolling(lookback).max()` SIN `.shift(1)`: el maximo del   |
//|   canal entra la propia barra que decide. Es lo contrario de la   |
//|   Donchian, y copiar el patron de aquella meteria un desfase de   |
//|   una barra en todas las senales.                                 |
//|                                                                  |
//| LA ENTRADA ES UN CRUCE, NO UN NIVEL                               |
//|   Hace falta la posicion en el rango de la barra 1 Y la de la 2:  |
//|   mirar solo la 1 convertiria "cruzar hacia arriba" en "estar por |
//|   encima", que dispara en cada barra en vez de una sola vez.      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpLookback   = 64;    // ventana del rango
input double   InpEntryLevel = 0.6911621046391909;  // posicion que hay que cruzar al alza
input double   InpExitLevel  = 0.4787967284446886;  // posicion que hay que cruzar a la baja
input int      InpSmaPeriod  = 272;   // media del filtro de tendencia
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Posicion del cierre dentro del rango de `lookback` barras que     |
//| TERMINAN en `desplaz`. Devuelve false si el rango es cero: pandas |
//| lo convierte en NaN y la comparacion resulta falsa.               |
//+------------------------------------------------------------------+
bool PosicionEnRango(const int desplaz, const int periodo, double &salida)
  {
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desplaz, periodo, h) != periodo) return(false);
   if(CopyLow(_Symbol,  _Period, desplaz, periodo, l) != periodo) return(false);
   double alto = h[ArrayMaximum(h)];
   double bajo = l[ArrayMinimum(l)];
   double rango = alto - bajo;
   if(rango == 0.0)
      return(false);
   double cierre = iClose(_Symbol, _Period, desplaz);
   salida = (cierre - bajo) / rango;
   return(true);
  }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo)
      return(false);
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

   double pos, pos_previa, sma;
   if(!PosicionEnRango(1, InpLookback, pos))        return;
   if(!PosicionEnRango(2, InpLookback, pos_previa)) return;
   if(!MediaCierres(1, InpSmaPeriod, sma))          return;

   bool cruce_alza = (pos_previa <  InpEntryLevel) && (pos >= InpEntryLevel);
   bool cruce_baja = (pos_previa >= InpExitLevel)  && (pos <  InpExitLevel);

   bool entrada = cruce_alza && (cierre > sma);
   bool salida  = cruce_baja || (cierre < sma);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
