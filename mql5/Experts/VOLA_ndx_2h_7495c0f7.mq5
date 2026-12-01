//+------------------------------------------------------------------+
//| VOLA_ndx_2h_7495c0f7.mq5                                         |
//| Compra de la contraccion extrema de rango en el Nasdaq con       |
//| salida por expansion o por stop de ATR, nunca por tiempo.        |
//|                                                                  |
//| EL PERCENTIL CUENTA MENORES O IGUALES, INCLUIDA LA PROPIA BARRA  |
//|   `np.mean(x <= x[-1])` sobre las 2.270 barras que TERMINAN en   |
//|   la que decide. La barra se cuenta a si misma, asi que el       |
//|   percentil nunca es 0: el minimo es 1/2270. Con `<` estricto    |
//|   la contraccion se dispararia una barra distinta.               |
//|                                                                  |
//| EL RANGO ESTA SUAVIZADO A 3 BARRAS ANTES DEL PERCENTIL           |
//|   `(high-low)/close` y despues `rolling(3).mean()`. Ni el 3 ni   |
//|   el ATR de 14 son parametros: estan fijos en el fuente.         |
//|                                                                  |
//| EL STOP SE FIJA EN LA ENTRADA Y NO SE MUEVE                      |
//|   `close - stop_atr * atr` con el ATR de la barra de entrada.    |
//|   Si el ATR fuera NaN el stop es -inf y nunca dispara. La salida |
//|   compara con `<=`, no con `<`.                                  |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0. La maquina de    |
//| estados es if/else, la barra que sale no vuelve a entrar.        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVentanaPct = 2270;                // ventana_pct
input double   InpPctBajo    = 0.20842428637088095; // pct_bajo
input double   InpPctAlto    = 0.7697208163434464;  // pct_alto
input int      InpMaFiltro   = 162;                 // ma_filtro
input double   InpStopAtr    = 4.632980674365542;   // stop_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define SUAVIZADO_N 3    // _SMOOTH_N, fijo en el fuente
#define ATR_N       14   // _ATR_N, fijo en el fuente

CTesisArnes arnes;

bool   dentro      = false;
double stop_precio = -DBL_MAX;   // -inf del fuente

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

//--- Rango normalizado suavizado a SUAVIZADO_N barras, para `cuantos`
//--- barras terminando en `desp`. salida[cuantos-1] es la barra `desp`.
bool RangoSuavizado(const int desp, const int cuantos, double &salida[])
  {
   int total = cuantos + SUAVIZADO_N - 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double rn[];
   ArrayResize(rn, total);
   for(int k = 0; k < total; k++)
     {
      if(c[k] <= 0.0) return(false);
      rn[k] = (h[k] - l[k]) / c[k];
     }
   ArrayResize(salida, cuantos);
   for(int k = 0; k < cuantos; k++)
     {
      double s = 0.0;
      for(int j = 0; j < SUAVIZADO_N; j++) s += rn[k + j];
      salida[k] = s / SUAVIZADO_N;
     }
   return(true);
  }

//--- Fraccion de las InpVentanaPct barras (incluida la 1) cuyo rango
//--- suavizado es <= al de la barra 1.
bool PercentilRango(double &salida)
  {
   double rs[];
   if(!RangoSuavizado(1, InpVentanaPct, rs)) return(false);
   double ultimo = rs[InpVentanaPct - 1];
   int cuenta = 0;
   for(int k = 0; k < InpVentanaPct; k++)
      if(rs[k] <= ultimo) cuenta++;
   salida = (double)cuenta / InpVentanaPct;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double pct = 0.0, ma = 0.0, atr = 0.0;
   bool hay_pct = PercentilRango(pct);
   bool hay_ma  = Media(1, InpMaFiltro, ma);
   bool hay_atr = AtrSimple(1, ATR_N, atr);

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(hay_pct && hay_ma && pct <= InpPctBajo && cierre > ma)
        {
         entrada = true;
         dentro  = true;
         stop_precio = hay_atr ? (cierre - InpStopAtr * atr) : -DBL_MAX;
        }
     }
   else
     {
      bool tope      = (cierre <= stop_precio);
      bool expansion = hay_pct && (pct >= InpPctAlto);
      if(tope || expansion)
        {
         salida = true;
         dentro = false;
         stop_precio = -DBL_MAX;
        }
     }

   //--- Conflicto: 0 barras. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
