//+------------------------------------------------------------------+
//| CALE_xtiusd_4h_819852ff.mq5                                      |
//| Ventana posterior al informe de inventarios en xtiusd 4h: compra |
//| la primera barra del miercoles con hora >= 14 si venia cayendo y |
//| por debajo de su media; suelta al recuperar el maximo previo o   |
//| a las hold_bars barras.                                          |
//|                                                                  |
//| LA BARRA DE ENTRADA ES LA PRIMERA DEL DIA CON HORA >= 14         |
//|   candidate & (cumsum por dia == 1). Con la rejilla 0/4/8/12/    |
//|   16/20 suele ser la de las 16:00, pero hay dias con barras      |
//|   ausentes, asi que el port recorre el dia natural hacia atras y |
//|   descarta la barra si ya hubo otra con hora >= 14. Las 14 UTC   |
//|   son una CONSTANTE del fuente, no un parametro.                 |
//|                                                                  |
//| TODO EL FILTRO ESTA EN LA BARRA ANTERIOR                         |
//|   prev_close = close.shift(1), ret_prev compara esa misma barra  |
//|   con la de n_barras_previas antes, la media va con shift(1) y   |
//|   level_max es high.rolling(n_barras_previas).max().shift(1).    |
//|   Ninguna ventana incluye la barra que decide.                   |
//|                                                                  |
//| LAS SALIDAS SE EMITEN POR SENAL, NO POR POSICION                 |
//|   El fuente recorre flatnonzero(entries) y marca una salida por  |
//|   cada entrada, abra o no el motor. El port lleva una lista de   |
//|   barridos, cada uno con SU nivel congelado, que disparan en la  |
//|   primera de las hold_bars barras siguientes cuyo maximo alcance |
//|   el nivel, o en la ultima. Sin nivel valido solo sale por       |
//|   plazo. El estado se calienta sobre la historia previa al       |
//|   arranque desplazado del tester, acotada a InpDesde.            |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpNBarrasPrevias = 14;   // n_barras_previas
input int      InpMaCorto        = 25;   // ma_corto
input int      InpHoldBars       = 9;    // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

//--- Constante del fuente: la publicacion es a las 14:30 UTC.
#define HORA_INFORME 14
#define TOPE_DIA     48
#define MAX_BARRIDOS 64

CTesisArnes arnes;

double g_nivel[MAX_BARRIDOS];
bool   g_tiene[MAX_BARRIDOS];
int    g_edad[MAX_BARRIDOS];
int    g_nb = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

void Empujar(const double nivel, const bool tiene)
  {
   if(g_nb >= MAX_BARRIDOS) return;
   g_nivel[g_nb] = nivel;
   g_tiene[g_nb] = tiene;
   g_edad[g_nb]  = 0;
   g_nb++;
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_nb - 1; j++)
     {
      g_nivel[j] = g_nivel[j + 1];
      g_tiene[j] = g_tiene[j + 1];
      g_edad[j]  = g_edad[j + 1];
     }
   g_nb--;
  }

//--- Primera barra del dia natural con hora >= HORA_INFORME.
bool PrimeraTrasInforme(const int desp, const datetime t)
  {
   long dia = (long)t / 86400;
   for(int j = desp + 1; j <= desp + TOPE_DIA; j++)
     {
      datetime tj = iTime(_Symbol, _Period, j);
      if(tj == 0) break;
      if((long)tj / 86400 != dia) break;
      MqlDateTime sj;
      TimeToStruct(tj, sj);
      if(sj.hour >= HORA_INFORME) return(false);
     }
   return(true);
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   double h1 = iHigh(_Symbol, _Period, desp);

   //--- Barridos pendientes primero: el fuente recorre j desde pos+1.
   for(int k = g_nb - 1; k >= 0; k--)
     {
      g_edad[k]++;
      bool recupera = g_tiene[k] && (h1 >= g_nivel[k]);
      if(recupera || g_edad[k] >= InpHoldBars)
        {
         salida = true;
         Quitar(k);
        }
     }

   //--- Entrada cruda.
   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.day_of_week != 3 || st.hour < HORA_INFORME)   // miercoles: pandas 2
      return(true);
   if(!PrimeraTrasInforme(desp, t))
      return(true);
   if(InpNBarrasPrevias < 1 || InpMaCorto < 1)
      return(true);

   //--- ret_prev = close.shift(1) / close.shift(1 + n) - 1 < 0
   double c[];
   int nc = InpNBarrasPrevias + 1;
   if(CopyClose(_Symbol, _Period, desp + 1, nc, c) != nc) return(true);
   double prev_close = c[nc - 1];               // barra desp + 1
   double base       = c[0];                    // barra desp + 1 + n
   if(base == 0.0 || !((prev_close / base - 1.0) < 0.0))
      return(true);

   //--- ma_corto sobre cierres, terminando en desp+1
   double cm[];
   if(CopyClose(_Symbol, _Period, desp + 1, InpMaCorto, cm) != InpMaCorto) return(true);
   double suma = 0.0;
   for(int q = 0; q < InpMaCorto; q++) suma += cm[q];
   if(!(prev_close < suma / InpMaCorto))
      return(true);

   //--- level_max: maximo de las n barras que terminan en desp+1
   double hh[];
   bool tiene_nivel = (CopyHigh(_Symbol, _Period, desp + 1, InpNBarrasPrevias, hh)
                       == InpNBarrasPrevias);
   double nivel = tiene_nivel ? hh[ArrayMaximum(hh)] : 0.0;

   entrada = true;
   Empujar(nivel, tiene_nivel);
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
   Print("CALE_819852ff: calentamiento sobre ", repasadas, " barras previas (",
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
