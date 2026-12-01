//+------------------------------------------------------------------+
//| MEAN_sp500_4h_20e68559.mq5                                       |
//| Compra del retroceso a la banda inferior en tendencia alcista    |
//| del S&P 500 en 4h; sale al recuperar la media corta, al perder   |
//| la larga o por plazo.                                            |
//|                                                                  |
//| LA BANDA ESCALA LA DESVIACION DE RETORNOS POR EL CIERRE          |
//|   `lower = sma_corta - k * std(pct_change) * close`. La          |
//|   desviacion es de RETORNOS porcentuales (ddof=1, el de pandas)  |
//|   sobre n_corta barras, y se multiplica por el CIERRE, no por la |
//|   media. Es la misma variante que MEAN_sp500_4h_4b09b974.        |
//|                                                                  |
//| LA VENTANA DE RETORNOS NECESITA UNA BARRA MAS                    |
//|   El primer pct_change es NaN, asi que rolling(n_corta) sobre    |
//|   retornos exige n_corta + 1 cierres.                            |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR                               |
//|   El fuente es if/else sobre in_position: la salida se evalua    |
//|   solo desde la barra siguiente. Conflictos segun el .md: 0.     |
//|   La guarda se deja igual por uniformidad.                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNLarga  = 328;                // n_larga
input int      InpNCorta  = 40;                 // n_corta
input double   InpKBanda  = 2.386590803722386;  // k_banda
input int      InpHoldMax = 44;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Desviacion ddof=1 de los retornos PORCENTUALES de `n` barras
//--- terminando en `desp`. Hacen falta n+1 cierres.
bool DesvRetornos(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double r[];
   ArrayResize(r, n);
   for(int k = 1; k < total; k++)
     {
      if(c[k - 1] <= 0.0) return(false);
      r[k - 1] = c[k] / c[k - 1] - 1.0;
     }
   double s = 0.0;
   for(int k = 0; k < n; k++) s += r[k];
   double m = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - m) * (r[k] - m);
   salida = MathSqrt(sc / (n - 1));
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double larga = 0.0, corta = 0.0, vol = 0.0;
   bool hay_larga = Media(1, InpNLarga, larga);
   bool hay_corta = Media(1, InpNCorta, corta);
   bool hay_vol   = DesvRetornos(1, InpNCorta, vol);

   //--- Mascaras crudas; NaN de pandas = false.
   bool regime_up   = hay_larga && cierre > larga;
   bool pullback    = hay_corta && hay_vol && cierre < (corta - InpKBanda * vol * cierre);
   bool raw_entry   = regime_up && pullback;
   bool recovery    = hay_corta && cierre > corta;
   bool regime_loss = hay_larga && cierre < larga;

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(raw_entry)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      if(recovery || regime_loss || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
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
