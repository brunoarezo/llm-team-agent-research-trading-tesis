//+------------------------------------------------------------------+
//| BREA_xauusd_4h_b8896a45.mq5                                      |
//| Ruptura de Donchian en el oro con stop de arrastre.              |
//|                                                                  |
//| UNA SENAL DE ENTRADA ESTANDO DENTRO SUBE EL PICO                 |
//|   El fuente tiene un `elif entries_vals[i]: running_max =        |
//|   max(running_max, close)`. O sea: una ruptura nueva mientras la |
//|   posicion sigue abierta NO abre nada, pero SI eleva el maximo   |
//|   de referencia del stop.                                        |
//|                                                                  |
//|   Es facil no verlo —esta en la rama `elif` de la salida— y sin  |
//|   el, el stop se queda anclado a un pico viejo. Como el pico ya  |
//|   se actualiza con el cierre en cada barra, en la practica solo  |
//|   difiere cuando el cierre de la ruptura no es el maximo, pero   |
//|   se replica igual: el trabajo del port es reproducir, no        |
//|   simplificar.                                                   |
//|                                                                  |
//| EL ATR ES DE 14 FIJO, no `n_trend` ni `n_exit`.                  |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS y la salida de canal tambien.            |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNEntry  = 50;                 // n_entry
input int      InpNTrend  = 51;                 // n_trend
input int      InpNExit   = 12;                 // n_exit
input double   InpAtrStop = 4.422767263968248;  // atr_stop
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_FIJO 14

CTesisArnes arnes;

bool   dentro = false;
double pico   = 0.0;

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

//--- Maximo de `n` maximos y minimo de `n` minimos terminando en `desp`.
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

//--- Rangos verdaderos de `n` barras terminando en `desp`, del mas antiguo al
//--- mas reciente. Necesita una barra extra para el primer cierre previo.
bool RangosVerdaderos(const int desp, const int n, double &tr[])
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   ArrayResize(tr, n);
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      tr[k - 1] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
  {
   double tr[];
   if(!RangosVerdaderos(desp, n, tr)) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += tr[k];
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

   double don_hi = 0.0, don_lo = 0.0, tend = 0.0, atr = 0.0;
   bool hay_hi   = MaxAltos(2, InpNEntry, don_hi);
   bool hay_lo   = MinBajos(2, InpNExit, don_lo);
   bool hay_tend = Media(1, InpNTrend, tend);
   bool hay_atr  = AtrSimple(1, ATR_FIJO, atr);

   bool entrada = hay_hi && hay_tend && cierre > don_hi && cierre > tend;
   bool canal   = hay_lo && (cierre < don_lo);

   bool salida = false;

   if(dentro)
     {
      if(cierre > pico)
         pico = cierre;
      bool golpe = hay_atr && (cierre < pico - InpAtrStop * atr);
      if(canal || golpe)
        { salida = true; dentro = false; pico = 0.0; }
      else if(entrada)
        {
         //--- Una ruptura estando dentro eleva el pico. Ver la cabecera.
         if(cierre > pico) pico = cierre;
        }
     }
   else
     {
      if(entrada)
        { dentro = true; pico = cierre; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
