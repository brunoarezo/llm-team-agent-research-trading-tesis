//+------------------------------------------------------------------+
//| OVER_gdaxi_1h_ce025646.mq5                                       |
//| Prima de riesgo overnight del gdaxi: compra en la barra de la    |
//| hora de entrada si el tramo ya cerrado viene subiendo y la       |
//| ultima barra no fue un choque de rango; suelta en la barra de la |
//| hora de salida o a las 48 barras.                                |
//|                                                                  |
//| TODO SE MIDE SOBRE LA BARRA ANTERIOR, NO SOBRE LA QUE DECIDE     |
//|   `trend_return = close.shift(1) / close.shift(1+trend_n) - 1` y |
//|   `ratio_rango = tr.shift(1) / tr.shift(1).rolling(atr_n).mean()`|
//|   La barra que dispara solo aporta su hora: su propio rango y su |
//|   propio cierre no entran en ninguna condicion.                  |
//|                                                                  |
//| LA MEDIA DE RANGO ES SIMPLE, NO WILDER                           |
//|   `tr.shift(1).rolling(atr_n, min_periods=atr_n).mean()` sobre   |
//|   las atr_n barras anteriores a la que decide. iATR daria otro   |
//|   numero y el port seria defectuoso aunque compilara.            |
//|                                                                  |
//| EL TOPE DE 48 BARRAS ES UNA CONSTANTE, NO UN PARAMETRO           |
//|   `hold_max = 48` esta escrito en el fuente y no sale de         |
//|   PARAM_SPACE: va como #define, no como input, para que el       |
//|   driver no pueda moverlo.                                       |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick. Calentar() repasa por EvaluarBarra las barras de       |
//|   [InpDesde, barra 1) sin operar; se acota a InpDesde porque en  |
//|   la etapa 2 el broker tiene historia anterior al parquet. El    |
//|   if/else del fuente impide entrada y salida en la misma barra:  |
//|   0 conflictos en el `.md`.                                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpEntryHour = 17;                  // entry_hour
input int      InpExitHour  = 9;                   // exit_hour
input int      InpTrendN    = 3;                   // trend_n
input double   InpMultRango = 2.270377602539955;   // mult_rango
input int      InpAtrN      = 16;                  // atr_n
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define HOLD_MAX 48

CTesisArnes arnes;

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Senales crudas de la barra cerrada `desp`.
void Crudas(const int desp, bool &entrada_raw, bool &hora_salida)
  {
   entrada_raw = false;
   hora_salida = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0)
      return;
   MqlDateTime st;
   TimeToStruct(t, st);
   hora_salida = (st.hour == InpExitHour);

   if(st.hour != InpEntryHour || InpAtrN < 1 || InpTrendN < 0)
      return;

   //--- trend_return sobre cierres YA cerrados: barra desp+1 contra desp+1+n.
   double c1 = iClose(_Symbol, _Period, desp + 1);
   double c2 = iClose(_Symbol, _Period, desp + 1 + InpTrendN);
   if(c1 <= 0.0 || c2 <= 0.0)
      return;
   double trend = c1 / c2 - 1.0;

   //--- Media simple del TR de las atr_n barras anteriores a la que decide,
   //--- y el TR de la ultima de ellas. Hace falta un cierre mas de historia.
   int total = InpAtrN + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp + 1, total, h) != total) return;
   if(CopyLow(_Symbol,   _Period, desp + 1, total, l) != total) return;
   if(CopyClose(_Symbol, _Period, desp + 1, total, c) != total) return;

   double suma = 0.0, last_tr = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p  = c[k - 1];
      double tr = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
      suma += tr;
      if(k == total - 1)
         last_tr = tr;               // el TR de la barra desp+1
     }
   double avg = suma / InpAtrN;
   //--- avg = 0 deja ratio en +inf (no_choque falso) o NaN (invalido): en las
   //--- dos ramas no hay senal.
   if(avg <= 0.0)
      return;

   double ratio = last_tr / avg;
   entrada_raw = (trend > 0.0) && (ratio <= InpMultRango);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   bool entrada_raw = false, hora_salida = false;
   Crudas(desp, entrada_raw, hora_salida);

   if(!g_en_pos)
     {
      if(entrada_raw)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if(hora_salida || g_barras >= HOLD_MAX)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
  }

//--- Barras cerradas de [InpDesde, barra 1), de la mas vieja a la mas
//--- nueva, solo para formar el estado: aqui no se opera.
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
   Print("OVER_ce025646: calentamiento sobre ", repasadas, " barras previas (dentro=",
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

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
