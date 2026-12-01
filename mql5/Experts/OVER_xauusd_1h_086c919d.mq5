//+------------------------------------------------------------------+
//| OVER_xauusd_1h_086c919d.mq5                                      |
//| Sobrenoche en el oro: compra al cierre americano salvo que el    |
//| precio venga pegado al maximo del dia, y suelta en la reapertura |
//| asiatica.                                                        |
//|                                                                  |
//| EL MAXIMO DEL DIA ES ACUMULADO, NO EL DEL DIA ENTERO             |
//|   `high.groupby(dia).cummax()`: en cada barra es el maximo de lo |
//|   que va del dia, no el maximo que el dia acabara teniendo. Usar |
//|   el maximo del dia completo seria mirar al futuro y ademas      |
//|   filtraria de mas.                                              |
//|                                                                  |
//|   El acumulador se reinicia al cambiar de dia, y el dia se toma  |
//|   de la marca de la barra.                                       |
//|                                                                  |
//| EL ATR ES DE MEDIA SIMPLE                                        |
//|   `tr.rolling(atr_n).mean()`. iATR() suaviza a la Wilder y no    |
//|   coincide nunca.                                                |
//|                                                                  |
//| LA BARRA QUE SALE NO ENTRA                                       |
//|   El fuente hace `continue` tras marcar la salida, asi que la    |
//|   barra de reapertura no puede abrir aunque sea hora de cierre.  |
//|   Con hora_apertura=2 y hora_cierre=22 no coinciden nunca, pero  |
//|   la salida por PLAZO si puede caer en una barra de las 22.      |
//|                                                                  |
//| NaN DEL ATR = NO ENTRA                                           |
//|   `close < umbral` con umbral NaN da False en pandas. Mientras   |
//|   el ATR calienta no se opera.                                   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraCierre    = 22;                   // hora_cierre
input int      InpHoraApertura  = 2;                    // hora_apertura
input double   InpFiltroExtremo = 0.42725134982088175;  // filtro_extremo
input int      InpAtrN          = 10;                   // atr_n
input int      InpHoldMax       = 43;                   // hold_max
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

CTesisArnes arnes;

bool     dentro     = false;
int      barras     = 0;
double   max_dia    = 0.0;
datetime dia_actual = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en la barra `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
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

   datetime hora_barra = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   //--- Maximo ACUMULADO del dia: se reinicia al cambiar de fecha.
   datetime dia = hora_barra - (hora_barra % 86400);
   if(dia != dia_actual)
     { dia_actual = dia; max_dia = 0.0; }
   if(alto > max_dia)
      max_dia = alto;

   MqlDateTime t;
   TimeToStruct(hora_barra, t);

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      if(t.hour == InpHoraApertura || barras >= InpHoldMax)
        {
         salida = true; dentro = false; barras = 0;
         //--- `continue` del fuente: esta barra ya no entra.
         if(arnes.Abierto())
            arnes.Cerrar();
         return;
        }
     }

   if(!dentro && t.hour == InpHoraCierre)
     {
      double atr = 0.0;
      if(AtrSimple(1, InpAtrN, atr)
         && cierre < max_dia - InpFiltroExtremo * atr)
        { entrada = true; dentro = true; barras = 0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
