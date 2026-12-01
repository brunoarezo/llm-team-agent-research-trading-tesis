//+------------------------------------------------------------------+
//| BREA_ndx_2h_852b9236.mq5                                         |
//| Continuacion de ruptura de maximos de N cierres en el Nasdaq 2h  |
//| con filtro de tendencia y de volumen sobre su MEDIANA.           |
//|                                                                  |
//| EL FILTRO DE VOLUMEN ES UNA MEDIANA, NO UNA MEDIA                |
//|   `volume.shift(1).rolling(vol_n).median()`: con vol_n = 80      |
//|   (par) pandas promedia los dos valores centrales. La ventana    |
//|   EXCLUYE la barra que decide, y se compara contra el volumen    |
//|   de ESA barra con `>` estricto. Es volumen de tics.             |
//|                                                                  |
//| TRES VENTANAS DESPLAZADAS Y UNA QUE NO                           |
//|   Los canales de cierres (`donchian_n` y `exit_n`) y la mediana  |
//|   van de la barra 2 a la n+1. La media de tendencia `trend_n` no |
//|   lleva shift y empieza en la 1.                                 |
//|                                                                  |
//| LAS DOS SENALES SALEN FILTRADAS POR EL ESTADO                    |
//|   `if in_position / else`: 245 entradas, 244 salidas (la ultima  |
//|   queda abierta). Conflictos medidos: 0. El plazo cuenta desde   |
//|   la barra siguiente a la entrada y sale con `>= hold_max`.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 73;                  // donchian_n
input int      InpTrendN    = 83;                  // trend_n
input int      InpVolN      = 80;                  // vol_n
input int      InpExitN     = 23;                  // exit_n
input int      InpHoldMax   = 49;                  // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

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

//--- Mediana del volumen de tics de `n` barras terminando en `desp`.
//--- Con n par, pandas promedia los dos centrales.
bool MedianaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double d[];
   ArrayResize(d, n);
   for(int k = 0; k < n; k++) d[k] = (double)v[k];
   ArraySort(d);
   salida = (n % 2 == 1) ? d[n / 2] : 0.5 * (d[n / 2 - 1] + d[n / 2]);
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

   double canal_alto = 0.0, canal_bajo = 0.0, sma = 0.0, mediana = 0.0;
   //--- Canales y mediana EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxCierres(2, InpDonchianN, canal_alto);
   bool hay_bajo = MinCierres(2, InpExitN, canal_bajo);
   bool hay_med  = MedianaVolumen(2, InpVolN, mediana);
   //--- La media de tendencia la INCLUYE: empieza en la 1.
   bool hay_sma  = Media(1, InpTrendN, sma);

   bool cond_entrada = hay_alto && hay_sma && hay_med
                       && cierre > canal_alto
                       && cierre > sma
                       && volumen > mediana;
   bool cond_salida  = hay_bajo && cierre < canal_bajo;

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      if(cond_salida || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
         barras = 0;
        }
     }
   else
     {
      if(cond_entrada)
        {
         entrada = true;
         dentro = true;
         barras = 0;
        }
     }

   //--- Conflicto: 0 barras medidas; con if/else no puede haberlo.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
