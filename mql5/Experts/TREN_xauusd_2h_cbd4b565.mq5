//+------------------------------------------------------------------+
//| TREN_xauusd_2h_cbd4b565.mq5                                      |
//| Ruptura de canal de Donchian de horizonte medio en el oro, con   |
//| salida por canal opuesto mas corto o por stop de ATR fijado en   |
//| la entrada.                                                      |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS, LAS SALIDAS SALEN DEL BUCLE DEL FUENTE  |
//|   `entries` se devuelve tal cual (close > canal), sin filtrar    |
//|   por posicion. El propio bucle de Python SI filtra: solo entra  |
//|   si `not in_position`, y ese estado coincide con el que lleva   |
//|   el arnes (abierto/cerrado), asi que replicarlo con             |
//|   `arnes.Abierto()` es equivalente.                              |
//|                                                                  |
//| EL STOP DE ATR SE FIJA UNA VEZ, EN LA BARRA DE ENTRADA           |
//|   `entry_price - atr_mult*atr`, con el precio y el ATR de ESE    |
//|   momento. No se recalcula ni se mueve mientras la posicion       |
//|   esta abierta (no es un trailing).                               |
//|                                                                  |
//| EL ATR NO VA DESPLAZADO, LOS DOS CANALES SI                      |
//|   `atr = tr.rolling(n_atr).mean()` incluye la barra que decide.  |
//|   `donchian_high_entry`/`donchian_low_exit` usan                  |
//|   `close.shift(1)`, se leen desde la barra 2.                     |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNEntrada = 21;                  // n_entrada
input int      InpNSalida  = 14;                  // n_salida
input double   InpAtrMult  = 2.842231814825954;   // atr_mult
input int      InpNAtr     = 11;                  // n_atr
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

double precio_entrada = 0.0;   // fijado al abrir, usado por el stop de ATR

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- Minimo de `n` cierres terminando en `desp`.
bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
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

   double canal_alto = 0.0, canal_bajo = 0.0, atr = 0.0;
   bool hay_alto = MaxCierres(2, InpNEntrada, canal_alto);
   bool hay_bajo = MinCierres(2, InpNSalida, canal_bajo);
   bool hay_atr  = AtrSimpleAqui(1, InpNAtr, atr);

   bool entrada_cruda = hay_alto && (c1 > canal_alto);

   bool entrada = false, salida = false;

   if(!arnes.Abierto())
     {
      if(entrada_cruda)
        {
         entrada = true;
         precio_entrada = c1;
        }
     }
   else
     {
      bool channel_exit = hay_bajo && (c1 < canal_bajo);
      bool atr_stop = hay_atr && (c1 < (precio_entrada - InpAtrMult * atr));
      if(channel_exit || atr_stop)
        {
         salida = true;
         precio_entrada = 0.0;
        }
     }

   //--- Conflicto: 0 barras en el fuente. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
