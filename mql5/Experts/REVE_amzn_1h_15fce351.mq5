//+------------------------------------------------------------------+
//| REVE_amzn_1h_15fce351.mq5                                        |
//| Provision de liquidez en amzn: compra la SEGUNDA barra del dia si |
//| la primera abrio con hueco bajista, absorbio la mayor parte de su |
//| rango y tuvo volumen por encima de la mediana reciente. Sale en   |
//| la ultima barra del dia (close_gap_exit = 0: sin salida anticipada|
//| por cierre de hueco).                                             |
//|                                                                   |
//| prev_close_of_day NO ES EL CIERRE DE AYER: ES EL CIERRE DE LA      |
//| PRIMERA BARRA DE AYER                                              |
//|   El fuente encadena `close.where(primera).ffill().shift(1)` y    |
//|   luego `.where(primera).ffill()` otra vez. Paso a paso: en la     |
//|   primera barra del dia D el resultado es el cierre de la PRIMERA  |
//|   barra del dia D-1, no su ultimo cierre. Es una rareza del fuente |
//|   y se porta tal cual, no lo que "deberia" ser.                    |
//|                                                                   |
//| LA MEDIANA DE VOLUMEN INCLUYE LA BARRA DE HOY                      |
//|   `median_vol_only` se calcula sobre la serie diaria (solo         |
//|   primeras barras) ANTES del shift final de 1 hora: en la primera  |
//|   barra de hoy ya incluye el volumen de hoy. El shift(1) posterior |
//|   lo deja disponible recien en la SEGUNDA barra del dia, que es    |
//|   donde se usa.                                                    |
//|                                                                   |
//| close_gap_exit = 0 EN ESTOS PARAMETROS: el termino `gap_closed` es |
//|   `False` siempre (if close_gap_exit: ... else False), asi que la  |
//|   salida es solo "ultima barra del dia".                           |
//|                                                                   |
//| LA ULTIMA BARRA DEL DIA SE DECIDE SOLO CON LA MARCA DE TIEMPO       |
//|   de la barra 0 (en formacion), nunca con su precio.               |
//|                                                                   |
//| CONFLICTO ENTRADA/SALIDA: 1 VEZ (segun el .md) — ocurre si un dia   |
//|   tiene exactamente 2 barras: la segunda es a la vez la de entrada |
//|   y la ultima del dia. La guarda ignora las dos; el estado propio  |
//|   (buffer de volumen, cierre de la primera barra de ayer) se       |
//|   actualiza igual, sin depender de si el arnes ejecuto algo.       |
//|                                                                   |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE         |
//|   Calentar() repasa EvaluarBarra sobre [InpDesde, barra 1) para    |
//|   que el buffer de volumen diario y el cierre de "ayer" lleguen     |
//|   formados al primer OnTick.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpGapMinPct      = 0.2726531763849622; // gap_min_pct
input int      InpGapAtrN        = 11;                 // gap_atr_n
input double   InpAbsorptionFrac = 0.67819561307087;    // absorption_frac
input double   InpVolMult        = 0.7989505328532;     // vol_mult
input int      InpCloseGapExit   = 0;                   // close_gap_exit
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define TESIS_BUFFER_VOL_MAX 128

CTesisArnes arnes;

double g_prev_first_close = -1.0;   // cierre de la primera barra del dia anterior
bool   g_segunda_pendiente = false; // la barra anterior fue la primera del dia
bool   g_stats_validas     = false;
double g_gap_hoy   = 0.0;
double g_pos_hoy    = 0.0;
double g_vol_hoy    = 0.0;
double g_mediana_vol = 0.0;

double g_buf_vol[TESIS_BUFFER_VOL_MAX];
int    g_buf_n   = 0;   // cantidad valida en el buffer (hasta el tope)
int    g_buf_tot = 0;   // cantidad total de dias vistos (para min_periods)

bool   g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

long DiaDe(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(-1);
   return((long)t / 86400);
  }

bool EsPrimeraDelDia(const int desp)
  {
   long hoy = DiaDe(desp);
   if(hoy < 0) return(false);
   long ayer = DiaDe(desp + 1);
   return(ayer < 0 || ayer != hoy);
  }

bool EsUltimaDelDia(const int desp)
  {
   long hoy = DiaDe(desp);
   if(hoy < 0) return(false);
   datetime tn = iTime(_Symbol, _Period, desp - 1);
   if(tn == 0) return(true);
   return((long)(tn / 86400) != hoy);
  }

//--- Empuja un volumen diario al buffer circular (ventana acotada al
//--- tope del arreglo, generoso frente a cualquier gap_atr_n razonable).
void EmpujarVolumen(const double v)
  {
   int cap = InpGapAtrN;
   if(cap > TESIS_BUFFER_VOL_MAX) cap = TESIS_BUFFER_VOL_MAX;
   if(cap < 1) cap = 1;

   if(g_buf_n < cap)
     {
      g_buf_vol[g_buf_n] = v;
      g_buf_n++;
     }
   else
     {
      for(int k = 0; k < cap - 1; k++)
         g_buf_vol[k] = g_buf_vol[k + 1];
      g_buf_vol[cap - 1] = v;
     }
   g_buf_tot++;
  }

//--- Mediana de las entradas validas del buffer (incluye la recien
//--- empujada). min_periods = max(3, gap_atr_n // 3).
bool MedianaVolumen(double &salida)
  {
   int min_periodos = InpGapAtrN / 3;
   if(min_periodos < 3) min_periodos = 3;
   if(g_buf_tot < min_periodos || g_buf_n < 1)
      return(false);

   double tmp[TESIS_BUFFER_VOL_MAX];
   for(int k = 0; k < g_buf_n; k++)
      tmp[k] = g_buf_vol[k];
   // orden simple por insercion: g_buf_n acotado a InpGapAtrN (chico).
   for(int i = 1; i < g_buf_n; i++)
     {
      double key = tmp[i];
      int j = i - 1;
      while(j >= 0 && tmp[j] > key) { tmp[j + 1] = tmp[j]; j--; }
      tmp[j + 1] = key;
     }
   if(g_buf_n % 2 == 1)
      salida = tmp[g_buf_n / 2];
   else
      salida = (tmp[g_buf_n / 2 - 1] + tmp[g_buf_n / 2]) / 2.0;
   return(true);
  }

//--- Una barra del bucle causal. Actualiza el estado propio en la
//--- primera barra del dia (siempre, sin importar si hay conflicto) y
//--- evalua entrada/salida con el estado ya actualizado.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   bool primera = EsPrimeraDelDia(desp);

   //--- Entrada: solo en la segunda barra del dia, con los datos de la
   //--- primera barra de HOY (recien calculados en la iteracion previa).
   if(g_segunda_pendiente && !primera)
     {
      if(g_stats_validas)
        {
         bool cond_gap  = g_gap_hoy < -InpGapMinPct;
         bool cond_abs  = g_pos_hoy > InpAbsorptionFrac;
         bool cond_vol  = g_vol_hoy > (g_mediana_vol * InpVolMult);
         entrada = cond_gap && cond_abs && cond_vol;
        }
     }
   g_segunda_pendiente = false;

   if(primera)
     {
      double open_hoy = iOpen(_Symbol, _Period, desp);
      double hi = iHigh(_Symbol, _Period, desp);
      double lo = iLow(_Symbol, _Period, desp);
      double cl = iClose(_Symbol, _Period, desp);
      long   v  = iVolume(_Symbol, _Period, desp);

      bool gap_ok = (g_prev_first_close > 0.0) && (open_hoy > 0.0);
      double gap  = gap_ok ? (open_hoy / g_prev_first_close - 1.0) * 100.0 : 0.0;

      double rango = hi - lo;
      double pos   = (rango > 0.0) ? (cl - lo) / rango : 0.5;

      EmpujarVolumen((double)v);
      double mediana = 0.0;
      bool mediana_ok = MedianaVolumen(mediana);

      g_gap_hoy      = gap;
      g_pos_hoy      = pos;
      g_vol_hoy      = (double)v;
      g_mediana_vol  = mediana;
      g_stats_validas = gap_ok && mediana_ok;
      g_segunda_pendiente = true;

      //--- Para manana: el cierre de la primera barra de HOY.
      if(cl > 0.0)
         g_prev_first_close = cl;
     }

   //--- Salida: ultima barra del dia (close_gap_exit = 0: sin termino
   //--- adicional por cierre de hueco).
   salida = EsUltimaDelDia(desp);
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
   Print("REVE_amzn_15fce351: calentamiento sobre ", repasadas, " barras previas");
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

   //--- Conflicto: 1 vez segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
