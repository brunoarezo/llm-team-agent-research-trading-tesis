//+------------------------------------------------------------------+
//| MEAN_usdchf_1h_972096ca.mq5                                      |
//| Prima de liquidez del franco: compra tras una caida grande en    |
//| sigma con poca actividad y el suelo reciente intacto; sale al    |
//| superar el maximo de la barra de senal, por stop en sigma o por  |
//| plazo.                                                           |
//|                                                                  |
//| LA VOLATILIDAD ES DE RETORNOS LOGARITMICOS, ddof=1               |
//|   `log(close/close.shift(1)).rolling(n_vol).std()`: hacen falta  |
//|   n_vol + 1 cierres porque el primer retorno es NaN.             |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS Y LA RAZON INCLUYE LA BARRA ACTUAL      |
//|   `volume / volume.rolling(n_vol).mean()`: la media SI incluye   |
//|   la barra que decide (sin shift). Es `iTickVolume`, no el real. |
//|   Con media cero pandas da inf o NaN y la comparacion es falsa.  |
//|                                                                  |
//| EL SUELO EXCLUYE LA BARRA ACTUAL                                 |
//|   `close.shift(1).rolling(n_vol).min()`: cierres 2..n_vol+1.     |
//|                                                                  |
//| EL STOP Y EL OBJETIVO SE FIJAN EN LA BARRA DE SENAL              |
//|   precio de entrada = cierre de la senal, objetivo = maximo de   |
//|   la barra de senal, sigma = la de la senal. El stop solo actua  |
//|   si esa sigma es > 0. if/else: la barra de entrada no sale.     |
//|   Conflictos segun el .md: 0. Guarda por uniformidad.            |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNVol      = 34;                  // n_vol
input double   InpKSigma    = 1.3356761090331932;  // k_sigma
input double   InpVMax      = 0.5310612987846712;  // v_max
input double   InpStopSigma = 3.781504426678974;   // stop_sigma
input int      InpHoldMax   = 17;                  // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool   dentro         = false;
int    barras         = 0;
double precio_entrada = 0.0;
double high_senal     = 0.0;
double sigma_entrada  = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Desviacion ddof=1 de los retornos LOGARITMICOS de `n` barras
//--- terminando en `desp`. Hacen falta n+1 cierres.
bool DesvLogRet(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0 || c[k] <= 0.0) return(false);
      r[k - 1] = MathLog(c[k] / c[k - 1]);
     }
   double s = 0.0;
   for(int k = 0; k < n; k++) s += r[k];
   double m = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - m) * (r[k] - m);
   salida = MathSqrt(sc / (n - 1));
   return(true);
  }

//--- Media del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   double h1 = iHigh(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double sigma = 0.0, vol_media = 0.0, min_n = 0.0;
   bool hay_sigma = DesvLogRet(1, InpNVol, sigma);
   bool hay_vol   = MediaVolumen(1, InpNVol, vol_media);
   bool hay_min   = MinCierres(2, InpNVol, min_n);      // shift(1)

   //--- Mascaras crudas; NaN de pandas = false.
   bool caida = false;
   if(c2 > 0.0 && hay_sigma)
     {
      double log_ret = MathLog(c1 / c2);
      caida = log_ret < (-InpKSigma * sigma);
     }
   bool baja_actividad = false;
   if(hay_vol && vol_media > 0.0)
     {
      double v_rel = (double)iTickVolume(_Symbol, _Period, 1) / vol_media;
      baja_actividad = v_rel < InpVMax;
     }
   bool suelo_intacto = hay_min && c1 > min_n;
   bool raw_entry = caida && baja_actividad && suelo_intacto;

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(raw_entry)
        {
         entrada = true; dentro = true; barras = 0;
         precio_entrada = c1;
         high_senal     = h1;
         sigma_entrada  = sigma;
        }
     }
   else
     {
      barras++;
      double ret_acumulado = (precio_entrada > 0.0) ? MathLog(c1 / precio_entrada) : 0.0;
      bool objetivo = c1 > high_senal;
      bool stop     = (sigma_entrada > 0.0) && (ret_acumulado < (-InpStopSigma * sigma_entrada));
      bool tiempo   = barras >= InpHoldMax;
      if(objetivo || stop || tiempo)
        {
         salida = true; dentro = false; barras = 0;
         precio_entrada = 0.0; high_senal = 0.0; sigma_entrada = 0.0;
        }
     }

   //--- Conflicto: 0 barras segun el .md. Guarda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
