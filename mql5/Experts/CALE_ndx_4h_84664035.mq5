//+------------------------------------------------------------------+
//| CALE_ndx_4h_84664035.mq5                                         |
//| Prima de cierre de semana en el Nasdaq: compra de la ultima      |
//| barra de 4h del viernes con filtro de media y techo de retorno   |
//| semanal.                                                         |
//|                                                                  |
//| LA ULTIMA BARRA DEL VIERNES SE DEDUCE DE LA REJILLA, NO DE LA    |
//| BARRA SIGUIENTE                                                  |
//|   `(idx + 4h).dayofweek == 5`: es viernes y la marca mas cuatro  |
//|   horas ya cae en sabado. En la rejilla del Nasdaq es la barra   |
//|   de las 20:00. El port suma 14400 s a iTime(1) y mira el dia.   |
//|                                                                  |
//| EL RETORNO SEMANAL VA DESDE EL PRIMER CIERRE DE LA SEMANA ISO    |
//|   `close / close.groupby(semana_iso).transform("first") - 1`:    |
//|   contra el cierre de la PRIMERA barra observada de esa semana   |
//|   (lunes a domingo). El port camina hacia atras mientras el      |
//|   lunes de la semana no cambie. Es un techo: `ret_week < ret_cap`.|
//|                                                                  |
//| LA SALIDA SE EVALUA ANTES QUE LA ENTRADA, SIN continue           |
//|   Tras salir, el mismo bucle puede volver a entrar en esa barra  |
//|   si la condicion se cumple. No ocurre con hold_bars = 9 y       |
//|   entradas solo los viernes, pero se replica tal cual.           |
//|                                                                  |
//| EL STOP ES PORCENTUAL SOBRE EL CIERRE: `close/entry - 1 <= -pct`,|
//|   y la salida por tiempo es `bars_since_entry >= hold_bars`.     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaN      = 46;                    // ma_n
input double   InpRetCap   = 0.03795695130543285;   // ret_cap
input int      InpHoldBars = 9;                     // hold_bars
input double   InpStopPct  = 0.07724691020028632;   // stop_pct
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// Una semana de 4h son unas 40 barras; 200 deja aire.
#define TOPE_BARRIDO 200

CTesisArnes arnes;

bool   dentro = false;
double p_ent  = 0.0;
int    barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Dia de la semana con la convencion de pandas (lunes 0).
int DowDeTiempo(const datetime t)
  {
   MqlDateTime st;
   TimeToStruct(t, st);
   return((st.day_of_week + 6) % 7);
  }

//--- Lunes de la semana de `t`, como marca de tiempo. El 1 de enero de 1970
//--- fue jueves, de ahi el +3 para que la semana empiece en lunes.
datetime LunesDe(const datetime t)
  {
   long dias = (long)t / 86400;
   long semana = (dias + 3) / 7;
   return((datetime)((semana * 7 - 3) * 86400));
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

//+------------------------------------------------------------------+
//| Cierre de la primera barra observada de la semana ISO de `desp`.  |
//+------------------------------------------------------------------+
bool PrimerCierreSemana(const int desp, double &salida)
  {
   datetime lunes = LunesDe(iTime(_Symbol, _Period, desp));
   int primera = desp;
   for(int k = desp + 1; k < desp + TOPE_BARRIDO; k++)
     {
      datetime t = iTime(_Symbol, _Period, k);
      if(t == 0 || LunesDe(t) != lunes) break;
      primera = k;
     }
   salida = iClose(_Symbol, _Period, primera);
   return(salida > 0.0);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t1 = iTime(_Symbol, _Period, 1);
   double c1 = iClose(_Symbol, _Period, 1);
   if(t1 == 0 || c1 <= 0.0)
      return;

   bool entrada = false, salida = false;

   //--- Salida primero, como el fuente.
   if(dentro)
     {
      barras++;
      double ret = c1 / p_ent - 1.0;
      if(barras >= InpHoldBars || ret <= -InpStopPct)
        { salida = true; dentro = false; p_ent = 0.0; barras = 0; }
     }

   //--- Entrada: sin `continue`, tambien en la barra de salida.
   if(!dentro)
     {
      bool ultima_viernes = (DowDeTiempo(t1) == 4)
                            && (DowDeTiempo(t1 + 14400) == 5);
      if(ultima_viernes)
        {
         double ma = 0.0, apertura_sem = 0.0;
         bool hay_ma  = Media(1, InpMaN, ma);
         bool hay_sem = PrimerCierreSemana(1, apertura_sem);
         if(hay_ma && hay_sem && c1 > ma
            && (c1 / apertura_sem - 1.0) < InpRetCap)
           {
            entrada = true; dentro = true;
            p_ent = c1; barras = 0;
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
