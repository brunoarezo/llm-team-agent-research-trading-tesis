//+------------------------------------------------------------------+
//| CALE_ethusd_1h_32c98266.mq5                                      |
//| Prima de dia de semana en ethusd: compra el arranque (domingo o  |
//| lunes, a entry_hour) tras una caida de fin de semana mas fuerte  |
//| que drop_mult desvios de la volatilidad reciente; suelta cuando  |
//| el precio recupera el cierre del viernes o a hold_bars barras.   |
//|                                                                  |
//| LA "SEMANA" ES UTC CORRIDA, LA CRIPTO NO CIERRA                  |
//|   friday_close/sunday_close son el ULTIMO cierre visto de ese    |
//|   dia (ffill), nunca el futuro: el port los busca retrocediendo  |
//|   desde la barra que decide hasta encontrar un viernes o un      |
//|   domingo (inclusive la propia barra, si hoy es ese dia).        |
//|                                                                  |
//| EL OBJETIVO DE SALIDA SE CONGELA EN LA ENTRADA                   |
//|   target_close = friday_close EN LA BARRA DE ENTRADA. La busqueda|
//|   hacia adelante del fuente (primera barra con close >= target,  |
//|   dentro de hold_bars) es, para un EA en vivo, un seguimiento     |
//|   barra a barra: se congela el objetivo al abrir y se revisa     |
//|   cada barra siguiente.                                          |
//|                                                                  |
//| bar_vol ES std(ddof=1) DE pct_change, DESPLAZADA UNA BARRA        |
//|   ret.rolling(vol_n, min_periods=vol_n).std().shift(1): la        |
//|   ventana de retornos termina en la barra ANTERIOR a la que      |
//|   decide (desp+1), nunca incluye el propio retorno de esa barra. |
//|                                                                  |
//| NO HACE FALTA Calentar(): el estado (objetivo, barras desde la   |
//| entrada) es el de una operacion abierta, no un buffer que se     |
//| llena "al pasar"; arranca plano igual que el motor de Python.    |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpEntryHour = 6;                      // entry_hour
input double   InpDropMult  = 1.2898136674814413;     // drop_mult
input int      InpVolN      = 126;                    // vol_n
input int      InpHoldBars  = 16;                     // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define PY_VIERNES 4   // pandas weekday: lunes=0 ... domingo=6
#define PY_DOMINGO 6
#define PY_LUNES   0
#define TOPE_DIA   400

CTesisArnes arnes;

bool   g_en_pos    = false;
double g_objetivo  = 0.0;
bool   g_hay_obj   = false;
int    g_barras    = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- weekday en convencion pandas (lunes=0...domingo=6) a partir de
//--- MqlDateTime.day_of_week (domingo=0...sabado=6).
int WeekdayPy(const MqlDateTime &st) { return((st.day_of_week + 6) % 7); }

//--- Ultimo cierre visto del dia `dow_py` (convencion pandas), buscando
//--- hacia atras desde `desp` e incluyendo la propia barra.
bool UltimoCierreDia(const int desp, const int dow_py, double &salida)
  {
   for(int j = desp; j <= desp + TOPE_DIA; j++)
     {
      datetime t = iTime(_Symbol, _Period, j);
      if(t == 0) return(false);
      MqlDateTime st; TimeToStruct(t, st);
      if(WeekdayPy(st) == dow_py)
        {
         double c = iClose(_Symbol, _Period, j);
         if(c <= 0.0) return(false);
         salida = c;
         return(true);
        }
     }
   return(false);
  }

//--- std muestral (ddof=1) de los `n` retornos de un cierre que terminan
//--- en la barra `desp` (close.pct_change().rolling(n)), SIN desplazar.
bool StdRetornosEn(const int desp, const int n, double &salida)
  {
   if(n < 2) return(false);
   double r[];
   ArrayResize(r, n);
   for(int k = 0; k < n; k++)
     {
      double a = iClose(_Symbol, _Period, desp + k);
      double b = iClose(_Symbol, _Period, desp + k + 1);
      if(a <= 0.0 || b <= 0.0) return(false);
      r[k] = a / b - 1.0;
     }
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += r[k];
   double media = suma / n;
   double sq = 0.0;
   for(int k = 0; k < n; k++) sq += (r[k] - media) * (r[k] - media);
   salida = MathSqrt(sq / (n - 1));
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   if(t == 0) return;
   MqlDateTime st; TimeToStruct(t, st);
   int weekday = WeekdayPy(st);

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0) return;

   bool entrada = false, salida = false;

   if(!g_en_pos)
     {
      bool entryWindow = ((weekday == PY_LUNES) || (weekday == PY_DOMINGO)) && (st.hour == InpEntryHour);
      if(entryWindow)
        {
         double fridayClose = 0.0, sundayClose = 0.0;
         bool hayFriday = UltimoCierreDia(1, PY_VIERNES, fridayClose);
         bool haySunday = UltimoCierreDia(1, PY_DOMINGO, sundayClose);

         //--- bar_vol: ventana de retornos que termina en la barra ANTERIOR
         //--- a la que decide (shift(1) => desde el indice 2).
         double barVol = 0.0;
         bool hayVol = StdRetornosEn(2, InpVolN, barVol);

         if(hayFriday && haySunday && hayVol)
           {
            double weekendRet = sundayClose / fridayClose - 1.0;
            double umbral = -InpDropMult * barVol;
            if(weekendRet < umbral)
              {
               entrada    = true;
               g_en_pos   = true;
               g_hay_obj  = hayFriday;
               g_objetivo = fridayClose;
               g_barras   = 0;
              }
           }
        }
     }
   else
     {
      g_barras++;
      bool recuperado = g_hay_obj && (c1 >= g_objetivo);
      if(recuperado || g_barras >= InpHoldBars)
        {
         salida   = true;
         g_en_pos = false;
        }
     }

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
