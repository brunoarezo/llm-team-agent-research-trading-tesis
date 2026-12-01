//+------------------------------------------------------------------+
//| TREN_xauusd_4h_8381c1e7.mq5                                      |
//| Seguimiento de tendencia en el oro por ruptura de canal con      |
//| filtro de expansion de rango y stop de arrastre.                 |
//|                                                                  |
//| EL CANAL SE HACE CON *CIERRES*, como en `1a7b356b` y al reves    |
//| que en `a7da2a45`.                                               |
//|                                                                  |
//| EL FILTRO ES LA *MEDIANA* DEL ATR SOBRE 342 BARRAS               |
//|   `atr.rolling(range_lookback).median()`: entra solo cuando la   |
//|   volatilidad actual supera su mediana de casi dos meses. Es una |
//|   ventana muy larga y una mediana, no una media — las dos cosas  |
//|   la separan de lo que uno escribiria por defecto.               |
//|                                                                  |
//| EL STOP DE ARRASTRE SE MIDE SOBRE EL MAXIMO DE *CIERRES*         |
//|   `running_max = max(running_max, close)`, no el maximo de la    |
//|   barra. Y usa el ATR VIGENTE, no el de la entrada.              |
//|                                                                  |
//| UNA ENTRADA PUEDE REABRIR EN LA MISMA BARRA QUE CIERRA           |
//|   El fuente comprueba `if entries and not in_position` DENTRO de |
//|   la rama de posicion, despues de haber salido. Medido sobre la  |
//|   serie completa, no ocurre nunca —cero barras con entrada y     |
//|   salida a la vez— pero se replica igual.                        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpEntryN     = 34;                 // entry_n
input int      InpExitN      = 36;                 // exit_n
input int      InpAtrN       = 9;                  // atr_n
input double   InpStopAtr    = 1.5279173170747427; // stop_atr
input int      InpRangeLook  = 342;                // range_lookback
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

double g_atr[];
int    g_natr = 0;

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

//--- Maximo y minimo de `n` CIERRES terminando en `desp`. Ver la cabecera:
//--- estas estrategias hacen el canal con cierres, no con extremos.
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

//--- ATR de media SIMPLE terminando en `desp`.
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

//--- Empuja en un buffer circular y devuelve la mediana si esta lleno.
void EmpujarAtr(const double v)
  {
   if(g_natr < InpRangeLook)
     {
      ArrayResize(g_atr, g_natr + 1);
      g_atr[g_natr] = v; g_natr++;
      return;
     }
   for(int k = 1; k < g_natr; k++) g_atr[k - 1] = g_atr[k];
   g_atr[g_natr - 1] = v;
  }

double MedianaAtr(void)
  {
   double v[];
   ArrayResize(v, g_natr);
   ArrayCopy(v, g_atr, 0, 0, g_natr);
   ArraySort(v);
   int m = g_natr / 2;
   return((g_natr % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double atr = 0.0;
   bool hay_atr = AtrSimple(1, InpAtrN, atr);
   if(hay_atr)
      EmpujarAtr(atr);
   bool hay_med = (g_natr >= InpRangeLook);
   double mediana = hay_med ? MedianaAtr() : 0.0;

   double hi = 0.0, lo = 0.0;
   bool hay_hi = MaxCierres(2, InpEntryN, hi);
   bool hay_lo = MinCierres(2, InpExitN, lo);

   bool entrada = hay_hi && hay_atr && hay_med
                  && cierre > hi && atr > mediana;
   bool canal = hay_lo && (cierre < lo);

   bool salida = false;

   if(dentro)
     {
      if(cierre > pico)
         pico = cierre;
      bool golpe = hay_atr && (cierre < pico - InpStopAtr * atr);
      if(canal || golpe)
        { salida = true; dentro = false; pico = 0.0; }
      //--- Reapertura en la misma barra. Ver la cabecera.
      if(entrada && !dentro)
        { dentro = true; pico = cierre; }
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
