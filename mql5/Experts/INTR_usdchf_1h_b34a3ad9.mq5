//+------------------------------------------------------------------+
//| INTR_usdchf_1h_b34a3ad9.mq5                                      |
//| Prima de dia de la semana en usdchf: compra en la primera barra  |
//| del dia objetivo tras un retroceso del precio, con objetivo y    |
//| stop en multiplos de ATR, o a las hold_bars.                     |
//|                                                                  |
//| EL ATR ES DE VENTANA FIJA 24, NO UN PARAMETRO                    |
//|   `_atr(df, period=24)` se llama siempre con 24: no esta en      |
//|   PARAM_SPACE y no se expone como input.                         |
//|                                                                  |
//| LA ENTRADA SOLO SE EVALUA EN LA PRIMERA BARRA DE CADA DIA         |
//|   `is_first_bar_of_day`: el dia (normalizado) de la barra actual |
//|   distinto al de la anterior. `dia_entrada` 0/1 selecciona lunes |
//|   o martes (dayofweek).                                          |
//|                                                                  |
//| ret_lookback USA DOS shift: close.shift(1)/close.shift(1+lookback)|
//|   En la barra decidida (desp=1) equivale a close(2)/close(2+lookback).|
//|                                                                  |
//| ENTRADA Y SALIDA SALEN FILTRADAS POR ESTADO (no hay conflicto     |
//|   posible: el fuente solo marca una u otra segun `in_position`). |
//|                                                                  |
//| ESTADO PROPIO (posicion, precio y ATR de entrada): HACE FALTA     |
//| Calentar() sobre la historia desde InpDesde.                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

#define ATR_PERIODO_FIJO 24   // no es un parametro: _atr(df, period=24)

input int      InpLookback   = 12;                   // lookback
input int      InpHoldBars   = 42;                   // hold_bars
input double   InpTargetAtr  = 0.9025718473832087;   // target_atr
input double   InpStopAtr    = 0.5042410805330402;   // stop_atr
input int      InpDiaEntrada = 0;                    // dia_entrada (0=lunes,1=martes)
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_posicion = false;
double g_entry_price = 0.0;
double g_entry_atr   = 0.0;
int    g_bars_held   = 0;
bool   g_caliente    = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE de ventana fija (24), terminando en `desp`.
bool AtrSimpleAt(const int desp, double &salida)
  {
   int n = ATR_PERIODO_FIJO;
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

//--- dayofweek (0=lunes..6=domingo) de la barra en `desp`.
int DiaDeLaSemana(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   // MqlDateTime.day_of_week: 0=domingo..6=sabado. pandas dayofweek: 0=lunes..6=domingo.
   int dow_mt5 = st.day_of_week;
   return((dow_mt5 + 6) % 7);
  }

bool EsPrimeraBarraDelDia(const int desp)
  {
   datetime t1 = iTime(_Symbol, _Period, desp);
   datetime t2 = iTime(_Symbol, _Period, desp + 1);
   if(t1 == 0 || t2 == 0) return(false);
   MqlDateTime s1, s2;
   TimeToStruct(t1, s1);
   TimeToStruct(t2, s2);
   return(!(s1.year == s2.year && s1.mon == s2.mon && s1.day == s2.day));
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double atr1;
   bool hay_atr1 = AtrSimpleAt(desp, atr1);

   if(g_en_posicion)
     {
      g_bars_held++;
      double cum_ret = c1 / g_entry_price - 1.0;
      bool hit_target = (g_entry_atr > 0.0) && (cum_ret >= InpTargetAtr * (g_entry_atr / g_entry_price));
      bool hit_stop   = (g_entry_atr > 0.0) && (cum_ret <= -InpStopAtr * (g_entry_atr / g_entry_price));
      bool time_exit  = g_bars_held >= InpHoldBars;
      if(hit_target || hit_stop || time_exit)
        {
         salida = true;
         g_en_posicion = false;
        }
     }
   else
     {
      bool primera = EsPrimeraBarraDelDia(desp);
      bool dia_ok  = primera && (DiaDeLaSemana(desp) == InpDiaEntrada);

      double c_lb  = iClose(_Symbol, _Period, desp + 1);
      double c_lb2 = iClose(_Symbol, _Period, desp + 1 + InpLookback);
      bool hay_ret = (c_lb > 0.0) && (c_lb2 > 0.0);
      double ret_lookback = hay_ret ? (c_lb / c_lb2 - 1.0) : 0.0;

      bool cond_entrada = dia_ok && hay_ret && (ret_lookback < 0.0) && hay_atr1;
      if(cond_entrada)
        {
         entrada = true;
         g_en_posicion = true;
         g_entry_price = c1;
         g_entry_atr   = atr1;
         g_bars_held   = 0;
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
   Print("INTR_b34a3ad9: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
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
