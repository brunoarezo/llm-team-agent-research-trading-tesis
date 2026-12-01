//+------------------------------------------------------------------+
//| BREA_xauusd_4h_c5227eca.mq5                                      |
//| Ruptura del maximo de N barras en el oro 4h filtrada por         |
//| tendencia y por actividad de tics sobre su MEDIANA de 60.        |
//|                                                                  |
//| EL FILTRO DE ACTIVIDAD ES UNA MEDIANA DE 60 FIJA, NO UNA MEDIA   |
//|   `volume.shift(1).rolling(60).median()`: el 60 no es parametro. |
//|   Con n par pandas promedia los dos centrales. La ventana        |
//|   EXCLUYE la barra que decide y `vol_ratio = volume / mediana`   |
//|   usa el volumen de ESA barra; se compara con `>` estricto. Con  |
//|   mediana cero pandas da inf (True) si hay volumen.              |
//|                                                                  |
//| LOS CANALES SON DE MAXIMOS Y MINIMOS, NO DE CIERRES              |
//|   `high.shift(1).rolling(n_donchian).max()` y                    |
//|   `low.shift(1).rolling(n_salida).min()`: de la barra 2 a la     |
//|   n+1. La media de tendencia no lleva shift y empieza en la 1.   |
//|                                                                  |
//| LAS DOS SENALES SALEN FILTRADAS POR EL ESTADO                    |
//|   `if not en_posicion / else`: 142 entradas, 142 operaciones.    |
//|   Conflictos medidos: 0. El plazo cuenta desde la barra          |
//|   siguiente a la entrada y sale con `>= hold_max`.               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNDonchian  = 14;                  // n_donchian
input double   InpKVol       = 1.6936273438031466;  // k_vol
input int      InpNTendencia = 45;                  // n_tendencia
input int      InpNSalida    = 7;                   // n_salida
input int      InpHoldMax    = 39;                  // hold_max
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

#define MEDIANA_N 60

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
   bool hay_alto = MaxAltos(2, InpNDonchian, canal_alto);
   bool hay_bajo = MinBajos(2, InpNSalida, canal_bajo);
   bool hay_med  = MedianaVolumen(2, MEDIANA_N, mediana);
   //--- La media de tendencia la INCLUYE: empieza en la 1.
   bool hay_sma  = Media(1, InpNTendencia, sma);

   bool vol_ok = false;
   if(hay_med)
     {
      if(mediana > 0.0)      vol_ok = (volumen / mediana) > InpKVol;
      else if(volumen > 0.0) vol_ok = true;      // inf > k_vol
     }

   bool cond_entrada = hay_alto && hay_sma && vol_ok
                       && cierre > canal_alto
                       && cierre > sma;
   bool cond_salida  = hay_bajo && cierre < canal_bajo;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cond_entrada)
        {
         entrada = true;
         dentro = true;
         barras = 0;
        }
     }
   else
     {
      barras++;
      if(cond_salida || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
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
