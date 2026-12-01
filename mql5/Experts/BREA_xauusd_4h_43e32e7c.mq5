//+------------------------------------------------------------------+
//| BREA_xauusd_4h_43e32e7c.mq5                                      |
//| Ruptura del canal de cierres en el oro 4h confirmada por         |
//| expansion del volumen de tics, salida por canal corto o plazo.   |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS, LAS SALIDAS SALEN DE LA MAQUINA         |
//|   `entries = breakout & volume_confirmed` se devuelve sin        |
//|   filtrar (442 entradas para 239 operaciones). Las salidas si    |
//|   pasan por el bucle; su `continue` tras salir impide reabrir    |
//|   el estado en la misma barra, asi que equivale a un if/else.    |
//|   Conflictos entrada+salida medidos: 0.                          |
//|                                                                  |
//| EL VOLUMEN SE COMPARA CON `>=`, NO CON `>`                       |
//|   `vol_ratio >= ratio_tics`. La media de volumen EXCLUYE la      |
//|   barra que decide (`volume.shift(1).rolling(lookback_tics)`) y  |
//|   el numerador es el volumen de esa barra. Con media cero pandas |
//|   da inf (True) si hay volumen y NaN (False) si no.              |
//|                                                                  |
//| LOS DOS CANALES SON DE CIERRES Y EXCLUYEN LA BARRA               |
//|   `close.shift(1).rolling(n)`: de la barra 2 a la n+1. El de     |
//|   salida es de solo 3 barras.                                    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN    = 55;                  // donchian_n
input double   InpRatioTics    = 1.227716350443116;   // ratio_tics
input int      InpLookbackTics = 19;                  // lookback_tics
input int      InpSalidaN      = 3;                   // salida_n
input int      InpHoldMax      = 34;                  // hold_max
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo y minimo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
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

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;
   double volumen = (double)iVolume(_Symbol, _Period, 1);

   double canal_alto = 0.0, canal_bajo = 0.0, vol_media = 0.0;
   //--- Canales y media de volumen EXCLUYEN la barra que decide.
   bool hay_alto = MaxCierres(2, InpDonchianN, canal_alto);
   bool hay_bajo = MinCierres(2, InpSalidaN, canal_bajo);
   bool hay_vol  = MediaVolumen(2, InpLookbackTics, vol_media);

   bool vol_ok = false;
   if(hay_vol)
     {
      if(vol_media > 0.0)    vol_ok = (volumen / vol_media) >= InpRatioTics;
      else if(volumen > 0.0) vol_ok = true;      // inf >= ratio
     }

   //--- `entries`, cruda: se emite haya o no posicion.
   bool entrada = hay_alto && cierre > canal_alto && vol_ok;
   bool quiebre = hay_bajo && cierre < canal_bajo;

   bool salida = false;
   if(dentro)
     {
      barras++;
      if(quiebre || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }
   else if(entrada)      // el `continue` del fuente: no reabre en la barra de salida
     {
      dentro = true;
      barras = 0;
     }

   //--- Conflicto: 0 barras medidas. La guarda queda por si acaso.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
