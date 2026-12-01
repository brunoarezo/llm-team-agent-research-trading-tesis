//+------------------------------------------------------------------+
//| TREN_sp500_4h_e183861f.mq5                                       |
//| Momentum de n_mom barras en el sp500 4h, confirmado por una      |
//| media larga y por volumen de tics por encima de su media.        |
//|                                                                  |
//| LAS DOS SENALES SON CRUDAS Y COMPARTEN EL FILTRO `valid`         |
//|   `valid = ret_n.notna() & sma_conf.notna() & vol_media.notna()` |
//|   multiplica a las DOS: la salida tambien exige que la media de  |
//|   volumen exista, aunque no la use. Sin ese detalle el port      |
//|   emitiria salidas durante el calentamiento del volumen.         |
//|                                                                  |
//| EL MOMENTUM ES UN COCIENTE DE CIERRES, NO UNA MEDIA              |
//|   `close / close.shift(n_mom) - 1`: cierre de la barra 1 contra  |
//|   el de la barra 1+n_mom. Si ese cierre no existe, no hay senal. |
//|                                                                  |
//| LA MEDIA DE VOLUMEN INCLUYE LA BARRA QUE DECIDE                  |
//|   `volume.rolling(n_vol).mean()` no lleva shift: la ventana      |
//|   empieza en la barra 1 y el volumen de esa barra entra en su    |
//|   propia media. El umbral es estricto (`>`).                     |
//|                                                                  |
//| LA SALIDA ES UN OR CON `<=` EN EL MOMENTUM                       |
//|   `(ret_n <= 0.0) | (close < sma_conf)`: el cero cuenta como     |
//|   salida; la perdida de la media es estricta.                    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNMom      = 132;                  // n_mom
input double   InpUmbralRet = 0.001141608797584407; // umbral_ret
input int      InpMaConf    = 150;                  // ma_conf
input int      InpNVol      = 48;                   // n_vol
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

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

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;
   double volumen = (double)iVolume(_Symbol, _Period, 1);

   double c_ago = iClose(_Symbol, _Period, 1 + InpNMom);
   bool hay_ago = (c_ago > 0.0);
   double ret_n = hay_ago ? (c1 / c_ago - 1.0) : 0.0;

   double sma = 0.0, vol_media = 0.0;
   bool hay_sma = Media(1, InpMaConf, sma);
   bool hay_vol = MediaVolumen(1, InpNVol, vol_media);

   //--- `valid` afecta a la entrada Y a la salida. Ver la cabecera.
   bool valido = hay_ago && hay_sma && hay_vol;

   bool entrada = valido
                  && ret_n > InpUmbralRet
                  && c1 > sma
                  && volumen > vol_media;

   bool salida = valido && ((ret_n <= 0.0) || (c1 < sma));

   //--- Conflicto: 0 barras. La guarda queda igual, por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
