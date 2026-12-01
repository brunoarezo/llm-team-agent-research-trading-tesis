//+------------------------------------------------------------------+
//| VOLA_ndx_4h_6fa5f5e0.mq5                                         |
//| Compra del ndx 4h tras una barra de capitulacion -retorno por    |
//| debajo de -k sigmas y cierre en la parte baja de su rango-       |
//| dentro de tendencia alcista; sale por objetivo, stop o plazo.    |
//|                                                                  |
//| LA SIGMA ES LA DESVIACION MUESTRAL DE RETORNOS SIMPLES           |
//|   `close.pct_change().rolling(vol_n).std()`: ddof=1 y retornos   |
//|   SIMPLES, no logaritmicos. min_periods por defecto = vol_n, asi |
//|   que exigen vol_n retornos validos (vol_n+1 cierres).           |
//|                                                                  |
//| UNA BARRA SIN RANGO NO ENTRA: (high-low).replace(0, nan)         |
//|   `close_pos = (close - low) / rango`. Con high == low el fuente |
//|   pone NaN y la entrada se apaga; no vale tratarlo como 0.       |
//|                                                                  |
//| SIN ATR20 NO HAY ENTRADA, AUNQUE LA SENAL ESTE                   |
//|   El bucle hace `if np.isnan(atr_i): continue` DENTRO de la rama |
//|   de entrada: la senal se descarta y la posicion no se abre. El  |
//|   ATR es de 20 barras fijas y es media SIMPLE del True Range.    |
//|                                                                  |
//| OBJETIVO Y STOP SE CONGELAN EN LA BARRA DE ENTRADA               |
//|   `entry_high = high[i]` y `entry_low_stop = low[i] - 1.0*atr_i` |
//|   -el multiplicador del stop es 1,0 fijo, no un parametro- y no  |
//|   se vuelven a mover: no es un trailing. Las tres salidas se     |
//|   comparan contra el CIERRE y el plazo usa `>=` (hold_max=9).    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVolN      = 11;                   // vol_n
input double   InpKSigma    = 1.3988802534509623;   // k_sigma
input double   InpPctCierre = 0.26357024604151463;  // pct_cierre
input int      InpTrendN    = 153;                  // trend_n
input int      InpHoldMax   = 9;                    // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_VENTANA 20

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double techo  = 0.0;   // entry_high
double suelo  = 0.0;   // entry_low_stop

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Desviacion MUESTRAL (ddof=1) de los `n` retornos SIMPLES que
//--- terminan en `desp`. Necesita n+1 cierres.
bool DesvRetornos(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   double s = 0.0;
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0) return(false);
      r[k - 1] = c[k] / c[k - 1] - 1.0;
      s += r[k - 1];
     }
   double media = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - media) * (r[k] - media);
   salida = MathSqrt(sc / (n - 1));
   return(true);
  }

//--- Media SIMPLE del True Range de `n` barras terminando en `desp`.
bool AtrMedia(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double s = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      s += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0)
      return;

   double sigma = 0.0, media = 0.0, atr = 0.0;
   bool hay_sigma = DesvRetornos(1, InpVolN, sigma);
   bool hay_media = Media(1, InpTrendN, media);
   bool hay_atr   = AtrMedia(1, ATR_VENTANA, atr);

   bool hay_ret = (c2 > 0.0);
   double ret = hay_ret ? (c1 / c2 - 1.0) : 0.0;

   //--- Una barra sin rango deja close_pos en NaN. Ver la cabecera.
   double rango = h1 - l1;
   bool hay_pos = (rango != 0.0);
   double pos = hay_pos ? (c1 - l1) / rango : 0.0;

   bool capitulacion = hay_ret && hay_sigma && (ret < -InpKSigma * sigma);
   bool cierre_bajo  = hay_pos && (pos <= InpPctCierre);
   bool alcista      = hay_media && (c1 > media);
   bool cruda        = capitulacion && cierre_bajo && alcista;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      //--- Sin ATR la senal se descarta: `continue` en el fuente.
      if(cruda && hay_atr)
        {
         entrada = true;
         dentro  = true;
         barras  = 0;
         techo   = h1;
         suelo   = l1 - 1.0 * atr;
        }
     }
   else
     {
      barras++;
      bool objetivo = (c1 > techo);
      bool stop     = (c1 < suelo);
      if(objetivo || stop || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; techo = 0.0; suelo = 0.0; }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
