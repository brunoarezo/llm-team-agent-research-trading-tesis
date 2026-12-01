//+------------------------------------------------------------------+
//| TREN_sp500_4h_30a0c8a0.mq5                                       |
//| Momentum de series temporales en el sp500: compra la ruptura del |
//| maximo de cierres de entry_n barras estando por encima de la     |
//| media de tendencia, y suelta al perder el minimo de cierres de   |
//| exit_n barras o esa misma media.                                 |
//|                                                                  |
//| LOS CANALES SON DE CIERRES Y EXCLUYEN LA BARRA QUE DECIDE        |
//|   `close.shift(1).rolling(entry_n).max()`: maximo y minimo se    |
//|   calculan sobre CIERRES -no sobre maximos y minimos- y el       |
//|   shift(1) deja fuera la barra actual, asi que el canal empieza  |
//|   en el desplazamiento 2. Sin ese shift una ruptura se compara   |
//|   consigo misma y la senal no se dispara nunca.                  |
//|                                                                  |
//| LA MEDIA DE TENDENCIA SI INCLUYE LA BARRA ACTUAL                 |
//|   `close.rolling(trend_n).mean()` sin shift: desplazamiento 1.   |
//|                                                                  |
//| LAS SENALES SON CRUDAS Y SE SOLAPAN                              |
//|   1.488 entradas y 4.233 salidas para 111 operaciones: el motor  |
//|   ignora las repetidas estando dentro o fuera. Un NaN en         |
//|   cualquiera de los tres canales apaga su termino (fillna        |
//|   (False)), no la barra entera: la salida es un OR, asi que      |
//|   `close < exit_low` desconocido no impide salir por la media.   |
//|                                                                  |
//| Port sin estado: todo se recalcula con CopyClose en cada barra,  |
//| asi que el arranque desplazado del tester no puede vaciar nada.  |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpEntryN = 41;                  // entry_n
input int      InpExitN  = 34;                  // exit_n
input int      InpTrendN = 151;                 // trend_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   //--- El shift(1) del fuente: los canales arrancan en la barra 2.
   double ce[], cs[], ct[];
   bool hay_entry = (CopyClose(_Symbol, _Period, 2, InpEntryN, ce) == InpEntryN);
   bool hay_exit  = (CopyClose(_Symbol, _Period, 2, InpExitN,  cs) == InpExitN);
   bool hay_trend = (CopyClose(_Symbol, _Period, 1, InpTrendN, ct) == InpTrendN);

   double entry_high = 0.0, exit_low = 0.0, trend_ma = 0.0;
   if(hay_entry)
      entry_high = ce[ArrayMaximum(ce)];
   if(hay_exit)
      exit_low = cs[ArrayMinimum(cs)];
   if(hay_trend)
     {
      double suma = 0.0;
      for(int i = 0; i < InpTrendN; i++)
         suma += ct[i];
      trend_ma = suma / InpTrendN;
     }

   bool sobre_tendencia = hay_trend && (cierre > trend_ma);
   bool bajo_tendencia  = hay_trend && (cierre < trend_ma);

   bool entrada = hay_entry && (cierre > entry_high) && sobre_tendencia;
   bool salida  = (hay_exit && (cierre < exit_low)) || bajo_tendencia;

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
