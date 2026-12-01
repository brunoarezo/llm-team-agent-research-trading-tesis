//+------------------------------------------------------------------+
//| CALE_usdjpy_1h_3fee9b25.mq5                                      |
//| Prima de liquidez del lunes en el yen: compra la primera barra   |
//| de la semana cuando abre con hueco bajista mayor que una         |
//| fraccion del ATR, y suelta cuando el cierre recupera el cierre   |
//| del viernes o al agotarse las 33 barras.                         |
//|                                                                  |
//| "SEMANA NUEVA" ES EL NUMERO DE SEMANA ISO, NO EL LUNES           |
//|   `dt.isocalendar().week != shift(1)...week`. La semana ISO      |
//|   empieza el lunes, asi que el numero cambia exactamente en la   |
//|   frontera del lunes 00:00 UTC. El port lo calcula sin tablas:   |
//|   1970-01-01 fue jueves, luego el indice de semana es            |
//|   (dias_desde_epoca + 3) / 7 con division entera, y basta        |
//|   compararlo con el de la barra anterior.                        |
//|                                                                  |
//| EL HUECO SE MIDE CONTRA LA APERTURA, NO CONTRA EL CIERRE         |
//|   `gap = prev_close_friday - open`, y `prev_close_friday` en una |
//|   barra de semana nueva es el cierre de la barra ANTERIOR, la    |
//|   ultima de la semana pasada. El umbral es `gap_atr * atr` con   |
//|   ATR de media SIMPLE de 30 barras (jamas iATR, que usa Wilder). |
//|   Sin ATR valido no hay entrada: el fuente hace                  |
//|   `entries & atr.notna()`.                                       |
//|                                                                  |
//| CON no_extend_gap = 0 NO SE EXIGE VELA ALCISTA                   |
//|   El best_param deja la condicion `close >= open` fuera. El port |
//|   la mantiene detras del mismo input para no cambiar la          |
//|   semantica si el driver pasara 1.                               |
//|                                                                  |
//| LA SALIDA SE DECIDE POR CADA SENAL, ABRA O NO EL MOTOR           |
//|   El fuente recorre `flatnonzero(entries)`. El port lleva una    |
//|   lista de barridos: cada uno congela SU objetivo (el cierre del |
//|   viernes de esa semana) y dispara en la primera de las 33       |
//|   barras siguientes cuyo cierre lo alcance, o en la 33 si no.    |
//|   El estado se calienta sobre la historia previa al arranque     |
//|   desplazado del tester, acotada a InpDesde.                     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input double   InpGapAtr       = 0.17441908717194907;  // gap_atr
input int      InpAtrN         = 30;                   // atr_n
input int      InpHoldBars     = 33;                   // hold_bars
input int      InpNoExtendGap  = 0;                    // no_extend_gap
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_BARRIDOS 64

CTesisArnes arnes;

double g_objetivo[MAX_BARRIDOS];
int    g_edad[MAX_BARRIDOS];
int    g_nb = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Indice global de semana ISO: 1970-01-01 fue jueves.
long SemanaIso(const datetime t) { return(((long)t / 86400 + 3) / 7); }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrMediaSimple(const int desp, const int n, double &salida)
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

void Empujar(const double objetivo)
  {
   if(g_nb >= MAX_BARRIDOS) return;
   g_objetivo[g_nb] = objetivo;
   g_edad[g_nb]     = 0;
   g_nb++;
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_nb - 1; j++)
     {
      g_objetivo[j] = g_objetivo[j + 1];
      g_edad[j]     = g_edad[j + 1];
     }
   g_nb--;
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   double   o1 = iOpen(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0 || o1 <= 0.0) return(false);

   //--- Barridos pendientes primero: el fuente recorre j desde i+1.
   for(int k = g_nb - 1; k >= 0; k--)
     {
      g_edad[k]++;
      bool fuego = (c1 >= g_objetivo[k]) || (g_edad[k] >= InpHoldBars);
      if(fuego)
        {
         salida = true;
         Quitar(k);
        }
     }

   //--- Entrada cruda.
   datetime t_prev = iTime(_Symbol, _Period, desp + 1);
   double   c_prev = iClose(_Symbol, _Period, desp + 1);
   if(t_prev != 0 && c_prev > 0.0)
     {
      bool semana_nueva = (SemanaIso(t) != SemanaIso(t_prev));
      if(semana_nueva)
        {
         double atr = 0.0;
         if(AtrMediaSimple(desp, InpAtrN, atr))
           {
            bool hueco = (c_prev - o1) > (InpGapAtr * atr);
            bool no_extiende = (InpNoExtendGap == 0) ? true : (c1 >= o1);
            if(hueco && no_extiende)
              {
               entrada = true;
               Empujar(c_prev);
              }
           }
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
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CALE_3fee9b25: calentamiento sobre ", repasadas, " barras previas (",
         g_nb, " barridos abiertos)");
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
   if(!EvaluarBarra(1, entrada, salida))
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
