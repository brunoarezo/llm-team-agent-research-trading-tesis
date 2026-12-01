//+------------------------------------------------------------------+
//| MEAN_tsla_1h_f16fe38e.mq5                                        |
//| Reversion intradia del hueco de apertura en tsla: compra la      |
//| segunda mitad de la primera barra del dia si abrio con hueco     |
//| bajista moderado (entre gap_min y gap_max ATR) y ya recupero una  |
//| fraccion del rango. Sale por stop, por plazo o al cierre del dia. |
//|                                                                  |
//| EL ATR SE MIRA CON UN DIA DE RETRASO, NO LA BARRA ACTUAL          |
//|   `atr_abs = TR.rolling(14).mean().shift(1)`: el ATR de la barra  |
//|   i usa el TR de las 14 barras que terminan en i-1. gap_threshold |
//|   se calcula con ese ATR dividido por el cierre previo (i-1).     |
//|                                                                  |
//| ref_close ES EL CIERRE DE LA BARRA ANTERIOR, NO EL DEL DIA PREVIO |
//|   `ref_close[is_first] = close.shift(1)[is_first]`: en la primera|
//|   barra del dia es sencillamente el cierre de la ultima barra del|
//|   dia anterior (no hay ffill raro aqui, a diferencia de otros     |
//|   ports de la misma familia).                                    |
//|                                                                  |
//| LA SALIDA TOPA CON EL FIN DE LA SESION DE ENTRADA, NO LA ACTUAL   |
//|   `session_last_i` se fija en el dia de la entrada. Causal: se    |
//|   verifica en cada barra si el dia actual difiere del dia de      |
//|   entrada (ya deberia haber cerrado) o si la barra actual es la   |
//|   ultima de su propio dia (comparando con la marca de tiempo de   |
//|   la barra 0, nunca su precio).                                   |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE        |
//|   Igual patron que el resto de la familia: Calentar() repasa      |
//|   EvaluarBarra sobre [InpDesde, barra 1) antes del primer OnTick.  |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md). El    |
//| fuente usa `continue` tras una salida, asi que una barra con       |
//| salida nunca evalua entrada en la misma iteracion.                 |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpGapMin  = 0.9422489428035419;  // gap_min
input double   InpGapMax  = 2.8401675382560683;  // gap_max
input double   InpFracRec = 0.5975595173671394;  // frac_rec
input int      InpHoldBars = 6;                  // hold_bars
input double   InpStopAtr = 2.5741981556993045;  // stop_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool     g_en_pos     = false;
int      g_barras     = 0;         // barras desde la entrada
double   g_stop_level = 0.0;
long     g_dia_entrada = 0;
bool     g_calentado  = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

long DiaDe(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(-1);
   return((long)t / 86400);
  }

//--- Promedio simple del True Range de 14 barras terminando en `desp`.
bool AtrSimple14(const int desp, double &salida)
  {
   int n = 14;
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

//--- atr_frac de la barra `desp`: ATR(14) terminando en desp+1, sobre el
//--- cierre de desp+1 (ver cabecera: ambos con un bar de retraso).
bool AtrFrac(const int desp, double &salida)
  {
   double atr_abs = 0.0;
   if(!AtrSimple14(desp + 1, atr_abs))
      return(false);
   double prev = iClose(_Symbol, _Period, desp + 1);
   if(prev <= 0.0)
      return(false);
   salida = atr_abs / prev;
   return(true);
  }

bool EsPrimeraDelDia(const int desp)
  {
   long hoy = DiaDe(desp);
   if(hoy < 0) return(false);
   long ayer = DiaDe(desp + 1);
   return(ayer < 0 || ayer != hoy);
  }

//--- Ultima barra de su propio dia: la barra mas reciente (desp-1, que
//--- puede ser la barra 0 en formacion) pertenece a otro dia.
//--- Solo se usa su marca de tiempo, nunca su precio.
bool EsUltimaDelDia(const int desp)
  {
   long hoy = DiaDe(desp);
   if(hoy < 0) return(false);
   datetime tn = iTime(_Symbol, _Period, desp - 1);
   if(tn == 0) return(true);
   return((long)(tn / 86400) != hoy);
  }

bool SenalEntrada(const int desp)
  {
   if(!EsPrimeraDelDia(desp))
      return(false);

   double atr_frac = 0.0;
   if(!AtrFrac(desp, atr_frac))
      return(false);

   double ref_close = iClose(_Symbol, _Period, desp + 1);
   double open_hoy  = iOpen(_Symbol, _Period, desp);
   if(ref_close <= 0.0 || open_hoy <= 0.0)
      return(false);
   double gap = open_hoy / ref_close - 1.0;

   double hi = iHigh(_Symbol, _Period, desp);
   double lo = iLow(_Symbol, _Period, desp);
   double cl = iClose(_Symbol, _Period, desp);
   double rango = hi - lo;
   if(rango <= 0.0)
      return(false);
   double frac_recovery = (cl - lo) / rango;

   bool cond_a = gap < -InpGapMin * atr_frac;
   bool cond_b = gap > -InpGapMax * atr_frac;
   bool cond_c = frac_recovery > InpFracRec;

   return(cond_a && cond_b && cond_c);
  }

//--- Una barra del bucle del fuente (if active_position ... continue;
//--- si no, revisa entrada). Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   if(g_en_pos)
     {
      g_barras++;
      double precio = iClose(_Symbol, _Period, desp);
      bool stop_hit  = (precio > 0.0) && (precio < g_stop_level);
      bool time_stop = (g_barras >= InpHoldBars);

      long hoy = DiaDe(desp);
      bool dia_terminado;
      if(hoy != g_dia_entrada)
         dia_terminado = true;              // ya deberia haber cerrado antes
      else
         dia_terminado = EsUltimaDelDia(desp);

      if(stop_hit || time_stop || dia_terminado)
        {
         salida   = true;
         g_en_pos = false;
        }
      return;   // el fuente hace `continue`: no evalua entrada en esta barra
     }

   if(SenalEntrada(desp))
     {
      entrada       = true;
      g_en_pos      = true;
      g_barras      = 0;
      g_dia_entrada = DiaDe(desp);

      double atr_frac = 0.0;
      AtrFrac(desp, atr_frac);              // ya valido: SenalEntrada lo exigio
      double cl = iClose(_Symbol, _Period, desp);
      double lo = iLow(_Symbol, _Period, desp);
      double atr_val = atr_frac * cl;
      g_stop_level = lo - InpStopAtr * atr_val;
     }
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
      repasadas++;
     }
   Print("MEAN_tsla_f16fe38e: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_calentado)
     {
      Calentar();
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

   //--- Conflicto: 0 barras. La guarda queda por regla de uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
