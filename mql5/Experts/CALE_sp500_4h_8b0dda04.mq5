//+------------------------------------------------------------------+
//| CALE_sp500_4h_8b0dda04.mq5                                       |
//| Calendario semanal en el S&P: compra el arranque de la semana    |
//| cuando la ANTERIOR no subio demasiado.                           |
//|                                                                  |
//| EL RETORNO ES ENTRE CIERRES DE SEMANA, NO ENTRE BARRAS           |
//|   `close.groupby(lunes).last().pct_change().shift(1)`: el cierre |
//|   de la ultima barra de cada semana frente al de la semana       |
//|   anterior, y despues desplazado otra semana. En la barra de     |
//|   arranque de la semana N se usa el retorno de la N-2 a la N-1.  |
//|                                                                  |
//|   Son DOS desplazamientos de semana, no de barra. Con barras de  |
//|   4h eso son unas sesenta barras, no una.                        |
//|                                                                  |
//| LA SEMANA SE IDENTIFICA POR SU LUNES                             |
//|   `idx.normalize() - to_timedelta(dayofweek)`. La primera barra  |
//|   observada de cada semana dispara la entrada, sea lunes real o  |
//|   el primer dia habil que haya.                                  |
//|                                                                  |
//| EL UMBRAL ES UN TECHO: `prev_week_return < ret_max` con          |
//|   ret_max = 0,149. Compra salvo que la semana previa se disparara.|
//|                                                                  |
//| EL STOP MIDE LA PERDIDA, no el nivel: `entry_price - close >     |
//|   stop_atr * atr_de_la_entrada`, con el ATR congelado al abrir.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpRetMax    = 0.14865269880982754; // ret_max
input int      InpHoldBars  = 9;                   // hold_bars
input double   InpStopAtr   = 0.5422214314741285;  // stop_atr
input int      InpAtrPeriod = 20;                  // atr_period
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

datetime g_semana = 0;
bool     g_hay_semana = false;
double   g_cierre_ultima = 0.0;    // cierre de la ultima barra vista de la semana
double   g_cierre_sem1 = 0.0;      // cierre final de la semana anterior
double   g_cierre_sem2 = 0.0;      // el de la anterior a esa
int      g_semanas = 0;

bool   dentro = false;
int    barras = 0;
double p_ent = 0.0, a_ent = 0.0;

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

//--- Lunes de la semana de `t`, como marca de tiempo. El 1 de enero de 1970
//--- fue jueves, de ahi el +3 para que la semana empiece en lunes.
datetime LunesDe(const datetime t)
  {
   long dias = (long)t / 86400;
   long semana = (dias + 3) / 7;
   return((datetime)((semana * 7 - 3) * 86400));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   datetime lunes = LunesDe(iTime(_Symbol, _Period, 1));
   bool nueva = (!g_hay_semana) || (lunes != g_semana);

   if(nueva)
     {
      //--- Al cambiar de semana, la que acaba de cerrar pasa a ser la previa.
      if(g_hay_semana)
        {
         g_cierre_sem2 = g_cierre_sem1;
         g_cierre_sem1 = g_cierre_ultima;
         g_semanas++;
        }
      g_semana = lunes; g_hay_semana = true;
     }

   double atr = 0.0;
   bool hay_atr = AtrSimple(1, InpAtrPeriod, atr);

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      double perdida = p_ent - cierre;
      bool golpe = (a_ent > 0.0) && (perdida > InpStopAtr * a_ent);
      if(golpe || barras >= InpHoldBars)
        { salida = true; dentro = false; }
     }
   else
     {
      //--- Hacen falta DOS semanas cerradas para tener el retorno previo.
      if(nueva && g_semanas >= 2 && g_cierre_sem2 > 0.0 && hay_atr)
        {
         double ret = g_cierre_sem1 / g_cierre_sem2 - 1.0;
         if(ret < InpRetMax)
           {
            entrada = true; dentro = true; barras = 0;
            p_ent = cierre; a_ent = atr;
           }
        }
     }

   //--- Se actualiza al final: el cierre de la ultima barra vista.
   g_cierre_ultima = cierre;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
