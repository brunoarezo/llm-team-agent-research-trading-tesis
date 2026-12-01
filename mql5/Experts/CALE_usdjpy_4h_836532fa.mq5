//+------------------------------------------------------------------+
//| CALE_usdjpy_4h_836532fa.mq5                                      |
//| Patron de calendario en el yen: compra del arranque de semana    |
//| tras cierre semanal debil, salida por banda superior o plazo.    |
//|                                                                  |
//| EL RETORNO SEMANAL ES ENTRE CIERRES DE LAS DOS SEMANAS ISO       |
//| ANTERIORES CON DATOS                                             |
//|   `week_last_close.shift(1) / week_last_close.shift(2) - 1`      |
//|   sobre la serie de semanas en orden de aparicion: en la primera |
//|   barra de la semana N se usa el cierre final de N-1 sobre el de |
//|   N-2. La semana ISO empieza en lunes, asi que se identifica por |
//|   su lunes. Umbral: `< -umbral_sem`.                             |
//|                                                                  |
//| LA ENTRADA ES LA PRIMERA BARRA DE CADA SEMANA, CRUDA             |
//|   `week_id != week_id.shift(1)`, mas `close < media`. No hay     |
//|   maquina de estados en la entrada.                              |
//|                                                                  |
//| LA SALIDA SE CALCULA POR ENTRADA, HACIA ADELANTE                 |
//|   De pos+1 a pos+hold_bars, la primera barra con                 |
//|   `close > media + k * desv` de ESA barra (la banda se mueve);   |
//|   si no aparece, en pos+hold_bars. La desviacion es rolling      |
//|   `.std()` de pandas: ddof = 1.                                  |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpUmbralSem = 0.004481147167004236;  // umbral_sem
input int      InpN         = 34;                    // n
input int      InpHoldBars  = 10;                    // hold_bars
input double   InpSalidaK   = 2.6190641504350007;    // salida_k
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// Dos semanas de 4h son unas 60 barras; 400 deja aire para festivos.
#define TOPE_BARRIDO 400

CTesisArnes arnes;

int g_barras[];    // barras transcurridas de cada entrada cruda pendiente
int g_n_pend = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Lunes de la semana de `t`, como marca de tiempo. El 1 de enero de 1970
//--- fue jueves, de ahi el +3 para que la semana empiece en lunes.
datetime LunesDe(const datetime t)
  {
   long dias = (long)t / 86400;
   long semana = (dias + 3) / 7;
   return((datetime)((semana * 7 - 3) * 86400));
  }

//--- Media y desviacion muestral (ddof=1) de `n` cierres terminando en `desp`.
bool MediaDesv(const int desp, const int n, double &media, double &desv)
  {
   if(n < 2) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   media = s / n;
   double acum = 0.0;
   for(int k = 0; k < n; k++) acum += (c[k] - media) * (c[k] - media);
   desv = MathSqrt(acum / (n - 1));
   return(true);
  }

//+------------------------------------------------------------------+
//| Cierre final de la semana anterior (barra 2) sobre el cierre     |
//| final de la semana anterior a esa, menos uno.                    |
//+------------------------------------------------------------------+
bool RetornoSemanaPrevia(double &ret)
  {
   datetime t2 = iTime(_Symbol, _Period, 2);
   if(t2 == 0) return(false);
   double c_sem1 = iClose(_Symbol, _Period, 2);
   datetime lunes1 = LunesDe(t2);
   for(int k = 3; k < TOPE_BARRIDO; k++)
     {
      datetime t = iTime(_Symbol, _Period, k);
      if(t == 0) return(false);
      if(LunesDe(t) == lunes1) continue;
      double c_sem2 = iClose(_Symbol, _Period, k);
      if(c_sem1 <= 0.0 || c_sem2 <= 0.0) return(false);
      ret = c_sem1 / c_sem2 - 1.0;
      return(true);
     }
   return(false);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t1 = iTime(_Symbol, _Period, 1);
   double c1 = iClose(_Symbol, _Period, 1);
   if(t1 == 0 || c1 <= 0.0)
      return;

   double media = 0.0, desv = 0.0;
   bool hay_banda = MediaDesv(1, InpN, media, desv);
   double banda = hay_banda ? (media + InpSalidaK * desv) : 0.0;

   //--- Salidas de las entradas pendientes: banda de la barra o plazo.
   bool salida = false;
   int vivos = 0;
   for(int k = 0; k < g_n_pend; k++)
     {
      g_barras[k]++;
      if((hay_banda && c1 > banda) || g_barras[k] >= InpHoldBars) { salida = true; continue; }
      g_barras[vivos++] = g_barras[k];
     }
   g_n_pend = vivos;

   //--- Entrada cruda: primera barra de la semana tras semana debil.
   datetime t2 = iTime(_Symbol, _Period, 2);
   bool inicio_semana = (t2 == 0) || (LunesDe(t1) != LunesDe(t2));
   bool entrada = false;
   if(inicio_semana && hay_banda && c1 < media)
     {
      double ret = 0.0;
      if(RetornoSemanaPrevia(ret) && ret < -InpUmbralSem)
         entrada = true;
     }
   if(entrada)
     {
      ArrayResize(g_barras, g_n_pend + 1);
      g_barras[g_n_pend++] = 0;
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
