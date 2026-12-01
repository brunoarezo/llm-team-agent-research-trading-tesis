//+------------------------------------------------------------------+
//| LIQU_audusd_30min_2fb38c72.mq5                                   |
//| Prima de liquidez en audusd durante el hueco de actividad minima:|
//| compra del retroceso con tics en el minimo y vela bajista fuerte,|
//| suelta al superar el maximo de la entrada o a las hold_max.      |
//|                                                                  |
//| EL PERCENTIL DE TICS ES UN RANKING SIMPLE, NO rank(pct=True)     |
//|   El fuente define su propia funcion: conteo de valores <= al    |
//|   actual dividido por el tamano de la ventana, por 100. SIN       |
//|   promediar empates (a diferencia de CARR_xauusd_ee2de9d3).      |
//|   Ademas la ventana NO exige min_periods=lookback: al arranque    |
//|   usa la ventana parcial disponible (max(0, i-window+1)).         |
//|                                                                  |
//| EL ATR ES EL CLASICO (TrueRange simple), NO depende del volumen  |
//|   de tics mas que para el filtro de actividad.                   |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN FILTRADAS POR ESTADO (0 conflictos).       |
//|                                                                  |
//| ESTADO PROPIO (posicion, maximo de entrada, barras en curso):    |
//| HACE FALTA Calentar() sobre la historia desde InpDesde.          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpLookback = 156;                  // lookback
input double   InpPctTics  = 15.774094178819844;   // pct_tics
input int      InpAtrN     = 25;                   // atr_n
input double   InpKAtr     = 0.4456806237112978;   // k_atr
input int      InpHoldMax  = 28;                   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_posicion = false;
double g_entry_high  = 0.0;
int    g_bars_held   = 0;
bool   g_caliente    = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en `desp`.
//---
//--- CopyHigh/Low/Close sobre un array local SIN ArraySetAsSeries llena en
//--- orden CRONOLOGICO ASCENDENTE (indice 0 = la barra mas vieja del rango
//--- pedido, indice creciente = mas reciente). Por eso c[k-1] es el cierre
//--- de la barra INMEDIATAMENTE ANTERIOR a h[k]/l[k]: esto es correcto
//--- (confirmado contra BREA_xauusd_2h_fa4941c7.mq5, ya verificado al 100%
//--- con el mismo patron). No es la causa de la divergencia.
bool AtrSimpleAt(const int desp, const int n, double &salida)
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

//--- Ranking simple de tick-volume(desp) dentro de las `lookback`
//--- barras que terminan en `desp` (ventana parcial si no hay tantas).
//---
//--- CORREGIDO: CopyTickVolume sobre un array local SIN ArraySetAsSeries
//--- llena en orden CRONOLOGICO ASCENDENTE (indice 0 = la barra MAS VIEJA
//--- del rango, no la actual). La barra `desp` —la que hay que rankear— es
//--- la ULTIMA copiada, raw[disponibles-1], no raw[0]. Usar raw[0] rankeaba
//--- el volumen de la barra mas vieja de la ventana contra el resto, que es
//--- casi otra variable: duplicaba el numero de entradas (1980 contra 978
//--- operaciones de Python, 8,30% emparejadas).
bool TickPctRankAt(const int desp, const int lookback, double &out)
  {
   long raw[];
   int disponibles = CopyTickVolume(_Symbol, _Period, desp, lookback, raw);
   if(disponibles <= 0) return(false);
   double actual = (double)raw[disponibles - 1];
   int count = 0;
   for(int k = 0; k < disponibles; k++)
      if((double)raw[k] <= actual) count++;
   out = (double)count / (double)disponibles * 100.0;
   return(true);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   double h1 = iHigh(_Symbol, _Period, desp);
   double l1 = iLow(_Symbol,  _Period, desp);
   double o1 = iOpen(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double tick_rank;
   bool hay_rank = TickPctRankAt(desp, InpLookback, tick_rank);

   double atr;
   bool hay_atr = AtrSimpleAt(desp, InpAtrN, atr);

   bool low_tick_activity = hay_rank && (tick_rank <= InpPctTics);

   double bar_return = c1 - o1;
   bool negative_bar = (bar_return < 0.0);

   bool strong_drop = false;
   if(hay_atr && atr != 0.0)
      strong_drop = (MathAbs(bar_return / atr) >= InpKAtr);

   double bar_range = h1 - l1;
   bool lower_third_close = false;
   if(bar_range > 0.0)
      lower_third_close = (((c1 - l1) / bar_range) <= (1.0 / 3.0));

   bool entry_condition = low_tick_activity && negative_bar && strong_drop && lower_third_close;

   if(!g_en_posicion)
     {
      if(entry_condition)
        {
         entrada = true;
         g_en_posicion = true;
         g_entry_high = h1;
         g_bars_held  = 0;
        }
     }
   else
     {
      g_bars_held++;
      bool hit_target = (c1 > g_entry_high);
      bool timed_out   = (g_bars_held >= InpHoldMax);
      if(hit_target || timed_out)
        {
         salida = true;
         g_en_posicion = false;
        }
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("LIQU_2fb38c72: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
         g_en_posicion, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!Procesar(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
