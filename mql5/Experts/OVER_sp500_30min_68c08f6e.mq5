//+------------------------------------------------------------------+
//| OVER_sp500_30min_68c08f6e.mq5                                    |
//| Sobrenoche del S&P en 30 minutos: compra la barra del cierre de  |
//| contado y suelta por plazo o por stop de ATR.                    |
//|                                                                  |
//| EN 30 MINUTOS EL MINUTO IMPORTA                                  |
//|   `(hora == hora_cierre) & (minuto == 0)`. Con barras de media   |
//|   hora, cada hora tiene DOS barras —:00 y :30— y solo la de :00  |
//|   entra. Un port que filtre solo por hora, como hacen los de 1h  |
//|   y 4h, dispararia el doble de operaciones.                      |
//|                                                                  |
//|   Es la unica de las 108 aprobadas en 30 minutos, asi que es la  |
//|   unica donde esta comprobacion aplica.                          |
//|                                                                  |
//| EL ATR SE CONGELA EN LA ENTRADA                                  |
//|   El nivel de stop se calcula con el ATR de la barra en que se   |
//|   abrio. Recalcularlo cada barra moveria el stop con la posicion |
//|   ya abierta.                                                    |
//|                                                                  |
//|   Y es de media SIMPLE del rango verdadero: `iATR` suaviza a la  |
//|   Wilder y no coincide nunca.                                    |
//|                                                                  |
//| EL STOP COMPARA CON EL CIERRE, NO CON EL MINIMO                  |
//|   `close_arr[i] < nivel_stop`. Con el minimo dispararia mucho    |
//|   antes y mas veces.                                             |
//|                                                                  |
//| EL CIERRE FORZADO DEL FINAL NO SE REPLICA                        |
//|   El fuente cierra lo que quede abierto en la ultima barra y     |
//|   descarta la entrada que cayera ahi. Esa salida no es una senal |
//|   sino el final del periodo: MT5 tampoco la produce y            |
//|   `conciliar` la deja fuera de comparacion.                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraCierre = 15;                 // hora_cierre
input int      InpHoldBars   = 13;                 // hold_bars
input int      InpAtrN       = 27;                 // atr_n
input double   InpStopAtr    = 1.660013800212239;  // stop_atr
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

bool   dentro  = false;
int    barras  = 0;
double p_ent   = 0.0;
double a_ent   = 0.0;
bool   hay_atr = false;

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

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      bool stop = hay_atr && (cierre < p_ent - InpStopAtr * a_ent);
      if(barras >= InpHoldBars || stop)
        { salida = true; dentro = false; barras = 0; hay_atr = false; }
     }

   //--- La hora Y el minuto. Ver la cabecera.
   if(!dentro && t.hour == InpHoraCierre && t.min == 0)
     {
      double atr = 0.0;
      hay_atr = AtrSimple(1, InpAtrN, atr);
      entrada = true; dentro = true; barras = 0;
      p_ent = cierre; a_ent = atr;
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
