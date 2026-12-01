//+------------------------------------------------------------------+
//| CALE_usdjpy_4h_a5239c87.mq5                                      |
//| Prima de reversion del cierre del viernes en el yen: compra en   |
//| la primera barra tras el viernes cuando el viernes fue debil y   |
//| cerro bajo su media.                                             |
//|                                                                  |
//| LA BARRA DE ENTRADA ES LA PRIMERA QUE YA NO ES VIERNES           |
//|   `weekday != 4 & weekday.shift(1) == 4`: en FX suele ser el     |
//|   domingo por la noche. Sus valores vienen todos de la barra     |
//|   anterior (la ultima del viernes) o mas atras.                  |
//|                                                                  |
//| EL "CIERRE DEL JUEVES" ES EL DE LA ULTIMA TRANSICION JUEVES ->   |
//| VIERNES, ARRASTRADO                                              |
//|   `close.shift(1).where(dow==4 & prev==3).ffill()`: el cierre de |
//|   la barra anterior a la primera barra de viernes mas reciente.  |
//|   Si una semana no tuvo esa transicion, el ffill deja vigente el |
//|   de la semana anterior. El port camina hacia atras buscando la  |
//|   transicion, no el jueves de calendario.                        |
//|                                                                  |
//| LA MEDIA Y EL ATR VAN DESPLAZADOS UNA BARRA                      |
//|   `.rolling(n).mean().shift(1)`: terminan en la barra 2, no en   |
//|   la 1. `fri_last_close < ma_fri` compara el cierre del viernes  |
//|   con la media que termina en ese mismo cierre.                  |
//|                                                                  |
//| EL PRECIO DE ENTRADA ES EL OPEN DE LA BARRA DE SENAL             |
//|   `entry_price = open_.iloc[pos]`; el objetivo es ese open mas   |
//|   tp_atr veces el ATR desplazado, y se toca con el MAXIMO:       |
//|   `high[j] >= target`, de pos+1 a pos+hold_bars, o vence ahi.    |
//|   Entradas crudas, cola de objetivos como en los otros CALE.     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpUmbralRet = -0.0014188314121590412; // umbral_ret
input int      InpMaN       = 28;                     // ma_n
input int      InpHoldBars  = 10;                     // hold_bars
input double   InpTpAtr     = 1.9049644935413999;     // tp_atr
input int      InpAtrN      = 8;                      // atr_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// Dos semanas de 4h son unas 60 barras; 400 deja aire para festivos.
#define TOPE_BARRIDO 400

CTesisArnes arnes;

double g_obj[];      // objetivo de cada entrada cruda pendiente
int    g_barras[];   // barras transcurridas desde esa entrada
int    g_n_pend = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int DowDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return((st.day_of_week + 6) % 7);   // lunes 0, como pandas
  }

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

//+------------------------------------------------------------------+
//| Cierre de la barra anterior a la transicion jueves -> viernes     |
//| mas reciente (el ffill del fuente).                               |
//+------------------------------------------------------------------+
bool UltimoCierreJueves(double &salida)
  {
   for(int k = 1; k < TOPE_BARRIDO; k++)
     {
      if(iTime(_Symbol, _Period, k + 1) == 0) return(false);
      if(DowDe(k) == 4 && DowDe(k + 1) == 3)
        {
         salida = iClose(_Symbol, _Period, k + 1);
         return(salida > 0.0);
        }
     }
   return(false);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   double o1 = iOpen(_Symbol, _Period, 1);
   if(c1 <= 0.0 || h1 <= 0.0 || o1 <= 0.0)
      return;

   //--- Salidas de las entradas pendientes: objetivo por el maximo, o plazo.
   bool salida = false;
   int vivos = 0;
   for(int k = 0; k < g_n_pend; k++)
     {
      g_barras[k]++;
      if(h1 >= g_obj[k] || g_barras[k] >= InpHoldBars) { salida = true; continue; }
      g_obj[vivos] = g_obj[k]; g_barras[vivos] = g_barras[k]; vivos++;
     }
   g_n_pend = vivos;

   //--- Entrada cruda: primera barra que ya no es viernes.
   bool entrada = false;
   bool fin_viernes = (iTime(_Symbol, _Period, 2) != 0)
                      && (DowDe(1) != 4) && (DowDe(2) == 4);
   if(fin_viernes)
     {
      double cierre_viernes = iClose(_Symbol, _Period, 2);
      double cierre_jueves = 0.0, ma = 0.0, atr = 0.0;
      bool hay_jue = UltimoCierreJueves(cierre_jueves);
      bool hay_ma  = Media(2, InpMaN, ma);           // .shift(1)
      bool hay_atr = AtrSimple(2, InpAtrN, atr);     // .shift(1)
      if(hay_jue && hay_ma && hay_atr && cierre_viernes > 0.0)
        {
         double ret_viernes = (cierre_viernes - cierre_jueves) / cierre_jueves;
         if(ret_viernes < InpUmbralRet && cierre_viernes < ma)
           {
            entrada = true;
            ArrayResize(g_obj, g_n_pend + 1);
            ArrayResize(g_barras, g_n_pend + 1);
            g_obj[g_n_pend] = o1 + InpTpAtr * atr;   // sobre el OPEN de la senal
            g_barras[g_n_pend] = 0;
            g_n_pend++;
           }
        }
     }

   //--- Conflicto: 0 barras. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
