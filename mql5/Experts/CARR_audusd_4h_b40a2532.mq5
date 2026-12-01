//+------------------------------------------------------------------+
//| CARR_audusd_4h_b40a2532.mq5                                      |
//| Carry del aussie por tenencia tras dos jornadas de rango         |
//| comprimido: entra en la primera barra del dia cuando las dos     |
//| jornadas anteriores tuvieron rango por debajo de la mediana de   |
//| 33 jornadas y el cierre diario iba sobre su media de 21; suelta  |
//| en la primera barra que expanda su rango o a las 15 barras.      |
//|                                                                  |
//| TODOS LOS INDICADORES DIARIOS VAN DESPLAZADOS UNA JORNADA        |
//|   El fuente agrupa por `df.index.normalize()` y luego aplica     |
//|   `shift(1)` o `shift(2)` ANTES de mapear a las barras           |
//|   intradia, asi que la jornada en curso nunca se usa. Como la    |
//|   entrada solo puede caer en la primera barra del dia, el port   |
//|   reconstruye las jornadas hacia atras desde el desplazamiento   |
//|   siguiente: la primera que encuentra ya es la de ayer. La       |
//|   "jornada anterior" es la anterior PRESENTE en la serie, no el  |
//|   dia de calendario anterior: los fines de semana no cuentan.    |
//|                                                                  |
//|   Rangos: mediana de R[d-1..d-33] (33 jornadas, min_periods      |
//|   completo). Media de cierres: C[d-1..d-21] (21 jornadas). Las   |
//|   dos compresiones comparan R[d-1] y R[d-2] contra la MISMA      |
//|   mediana desplazada.                                            |
//|                                                                  |
//| LA SALIDA MIRA EL RANGO DE LA BARRA CONTRA SU PROPIA MEDIANA     |
//|   `bar_range.rolling(33).median().shift(1)`: la mediana EXCLUYE  |
//|   la barra evaluada. Una mediana de cero deja el cociente en     |
//|   infinito, que en pandas si supera el umbral; el port lo        |
//|   reproduce en vez de descartarlo.                               |
//|                                                                  |
//| LAS SALIDAS SE MARCAN POR SENAL, NO POR POSICION                 |
//|   199 senales de entrada dan 170 operaciones: el fuente recorre  |
//|   `flatnonzero(entries)` y marca un barrido por cada una, se     |
//|   haya abierto o no. El port lleva la lista de barridos          |
//|   pendientes y la calienta sobre la historia anterior al         |
//|   arranque desplazado del tester, acotada a InpDesde.            |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 6 VECES (segun el .md). En   |
//|   esas seis el motor NO abre ni cierra: la guarda es obligatoria.|
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpRangeLookback = 33;                   // range_lookback
input double   InpCompressMult  = 0.9301957098244436;   // compress_mult
input int      InpMaN           = 21;                   // ma_n
input double   InpExpMult       = 1.3596921382184974;   // exp_mult
input int      InpHoldMax       = 15;                   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_BARRAS_ATRAS 900
#define MAX_DIAS         1000
#define MAX_BARRIDOS     64

CTesisArnes arnes;

int  g_edad[MAX_BARRIDOS];
int  g_nb = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//--- Mediana de pandas sobre un array ordenado.
double MedianaOrdenada(const double &v[], const int n)
  {
   if(n <= 0) return(0.0);
   if(n % 2 == 1) return(v[n / 2]);
   return(0.5 * (v[n / 2 - 1] + v[n / 2]));
  }

//--- Primera barra de su jornada: day[i] != day[i-1].
bool PrimeraDelDia(const int desp)
  {
   datetime t  = iTime(_Symbol, _Period, desp);
   datetime tp = iTime(_Symbol, _Period, desp + 1);
   if(t == 0) return(false);
   if(tp == 0) return(true);
   return(DiaDe(t) != DiaDe(tp));
  }

//+------------------------------------------------------------------+
//| Reconstruye las jornadas CERRADAS anteriores a `desp` y devuelve |
//| el setup diario: dos rangos comprimidos y cierre sobre la media. |
//+------------------------------------------------------------------+
bool SetupDiario(const int desp, bool &setup)
  {
   setup = false;

   int total = Bars(_Symbol, _Period);
   int disponibles = total - (desp + 1);
   if(disponibles <= 0) return(false);
   int K = (int)MathMin(MAX_BARRAS_ATRAS, disponibles);

   double h[], l[], c[];
   datetime tm[];
   if(CopyHigh(_Symbol,  _Period, desp + 1, K, h)  != K) return(false);
   if(CopyLow(_Symbol,   _Period, desp + 1, K, l)  != K) return(false);
   if(CopyClose(_Symbol, _Period, desp + 1, K, c)  != K) return(false);
   if(CopyTime(_Symbol,  _Period, desp + 1, K, tm) != K) return(false);

   //--- Se recorre de la barra mas nueva a la mas vieja: la primera de
   //--- cada grupo es la ULTIMA de esa jornada, y su cierre es el diario.
   double rango[MAX_DIAS], cierre[MAX_DIAS];
   int nd = 0;
   datetime dia_actual = 0;
   double hi = 0.0, lo = 0.0;

   for(int a = K - 1; a >= 0; a--)
     {
      datetime d = DiaDe(tm[a]);
      if(nd == 0 || d != dia_actual)
        {
         if(nd > 0)
            rango[nd - 1] = hi - lo;      // se cierra el grupo anterior
         if(nd >= MAX_DIAS) break;
         dia_actual = d;
         hi = h[a]; lo = l[a];
         cierre[nd] = c[a];               // ultima barra de la jornada
         nd++;
        }
      else
        {
         if(h[a] > hi) hi = h[a];
         if(l[a] < lo) lo = l[a];
        }
     }
   if(nd > 0) rango[nd - 1] = hi - lo;

   //--- Si la copia se trunco, la jornada mas vieja puede estar partida.
   if(K < disponibles && nd > 0) nd--;

   int necesarias = (int)MathMax(InpRangeLookback, InpMaN);
   if(nd < necesarias) return(false);

   //--- rango[0] es la jornada d-1, rango[1] la d-2, y asi.
   double med[];
   ArrayResize(med, InpRangeLookback);
   for(int k = 0; k < InpRangeLookback; k++) med[k] = rango[k];
   ArraySort(med);
   double mediana = MedianaOrdenada(med, InpRangeLookback);

   double suma = 0.0;
   for(int k = 0; k < InpMaN; k++) suma += cierre[k];
   double ma_prev = suma / InpMaN;

   bool comp1 = (rango[0] < InpCompressMult * mediana);
   bool comp2 = (rango[1] < InpCompressMult * mediana);
   bool sobre_ma = (cierre[0] > ma_prev);

   setup = comp1 && comp2 && sobre_ma;
   return(true);
  }

//--- bar_range / bar_range.rolling(33).median().shift(1) > exp_mult
bool ExpansionDeRango(const int desp)
  {
   int n = InpRangeLookback;
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp + 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,  _Period, desp + 1, n, l) != n) return(false);

   double r[];
   ArrayResize(r, n);
   for(int k = 0; k < n; k++) r[k] = h[k] - l[k];
   ArraySort(r);
   double mediana = MedianaOrdenada(r, n);

   double rango = iHigh(_Symbol, _Period, desp) - iLow(_Symbol, _Period, desp);
   if(mediana == 0.0)
      return(rango > 0.0);            // cociente infinito: pandas dice si
   return((rango / mediana) > InpExpMult);
  }

void Empujar(void)
  {
   if(g_nb >= MAX_BARRIDOS) return;
   g_edad[g_nb] = 0;
   g_nb++;
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_nb - 1; j++)
      g_edad[j] = g_edad[j + 1];
   g_nb--;
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);

   //--- Barridos pendientes primero: el fuente recorre pos desde i+1.
   if(g_nb > 0)
     {
      bool expansion = ExpansionDeRango(desp);
      for(int k = g_nb - 1; k >= 0; k--)
        {
         g_edad[k]++;
         if(expansion || g_edad[k] >= InpHoldMax)
           {
            salida = true;
            Quitar(k);
           }
        }
     }

   //--- Entrada: solo en la primera barra de la jornada.
   if(PrimeraDelDia(desp))
     {
      bool setup = false;
      if(SetupDiario(desp, setup) && setup)
        {
         entrada = true;
         Empujar();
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
   Print("CARR_b40a2532: calentamiento sobre ", repasadas, " barras previas (",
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

   //--- Conflicto: 6 barras segun el .md. Ahi el motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
