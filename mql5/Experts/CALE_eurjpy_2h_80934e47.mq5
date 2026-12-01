//+------------------------------------------------------------------+
//| CALE_eurjpy_2h_80934e47.mq5                                      |
//| Arranque de semana en eurjpy 2h: compra la primera barra del     |
//| lunes cuando la semana YA CERRADA rindio menos que ret_max, y    |
//| suelta por plazo (hold_bars) o por objetivo de tp_atr ATR.       |
//|                                                                  |
//| "SEMANA" ES EL TRAMO ENTRE DOS PRIMERAS BARRAS DE LUNES          |
//|   monday_first = (dow == 0) & (dow.shift(1) != 0), y week_num es |
//|   su cumsum. El retorno de la semana anterior es                 |
//|   (cierre de la ultima barra antes de este lunes - apertura de   |
//|   la primera barra de AQUEL lunes) / esa apertura. El port lo    |
//|   reconstruye retrocediendo hasta el monday_first anterior; si   |
//|   se acaba la historia usa la barra mas vieja, que es lo que     |
//|   hace la semana 0 de pandas.                                    |
//|                                                                  |
//| EL PRECIO Y EL ATR DE LA SALIDA SON LOS DE LA BARRA DE SENAL     |
//|   entry_price = open[i] y entry_atr = atr[i] SIN desplazar: son  |
//|   la contabilidad interna del fuente, no el precio al que el     |
//|   arnes llena (la apertura de la barra siguiente). El port lleva |
//|   los dos aparte para que el objetivo tp_atr * atr / precio se   |
//|   evalue exactamente igual. Sin ATR valido el objetivo es        |
//|   infinito y solo sale por plazo.                                |
//|                                                                  |
//| EL ATR ES DE MEDIA SIMPLE, NUNCA iATR (seria Wilder).            |
//|                                                                  |
//| EL ESTADO SE CALIENTA                                            |
//|   bars_in_trade, entry_price y entry_atr son estado propio y el  |
//|   tester no dispara OnTick sobre la historia con la que adelanta |
//|   el arranque: Calentar() la repasa, acotada a InpDesde.         |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input double   InpRetMax   = -0.0026996215530577486;  // ret_max
input int      InpHoldBars = 33;                      // hold_bars
input double   InpTpAtr    = 3.4951309194791707;      // tp_atr
input int      InpAtrN     = 37;                      // atr_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define TOPE_SEMANA 400

CTesisArnes arnes;

bool   g_en_pos    = false;
double g_precio    = 0.0;
double g_atr       = 0.0;
bool   g_tiene_atr = false;
int    g_barras    = 0;
bool   g_caliente  = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE de `n` barras terminando en `desp`.
bool AtrSimpleEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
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

//--- Primera barra de la semana: lunes cuya barra anterior no es lunes.
//--- Sin barra anterior, pandas compara contra NaN y da verdadero.
bool PrimeraDeLunes(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.day_of_week != 1) return(false);      // lunes: pandas 0, MqlDateTime 1

   datetime tp = iTime(_Symbol, _Period, desp + 1);
   if(tp == 0) return(true);
   MqlDateTime sp;
   TimeToStruct(tp, sp);
   return(sp.day_of_week != 1);
  }

//--- Retorno de la semana cerrada inmediatamente anterior a `desp`.
bool RetornoSemanaPrevia(const int desp, double &salida)
  {
   if(iTime(_Symbol, _Period, desp + 1) == 0)
      return(false);                            // no hay semana previa

   int inicio = -1;
   for(int j = desp + 1; j <= desp + TOPE_SEMANA; j++)
     {
      if(iTime(_Symbol, _Period, j) == 0)
        { inicio = j - 1; break; }              // barra mas vieja: semana 0
      if(PrimeraDeLunes(j))
        { inicio = j; break; }
     }
   if(inicio < 0) return(false);

   double apertura = iOpen(_Symbol, _Period, inicio);
   double cierre   = iClose(_Symbol, _Period, desp + 1);
   if(apertura == 0.0 || cierre <= 0.0) return(false);

   salida = (cierre - apertura) / apertura;
   return(true);
  }

//+------------------------------------------------------------------+
//| Evalua la barra cerrada `desp` y avanza la maquina de estados.   |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   //--- Entrada cruda del fuente.
   bool senal = false;
   if(PrimeraDeLunes(desp))
     {
      double ret_prev = 0.0;
      if(RetornoSemanaPrevia(desp, ret_prev) && ret_prev < InpRetMax)
         senal = true;
     }

   //--- Salida primero: el fuente evalua `if in_pos` antes de la entrada.
   if(g_en_pos)
     {
      g_barras++;
      double ret = (g_precio != 0.0) ? (c1 - g_precio) / g_precio : 0.0;
      bool objetivo = false;
      if(g_precio != 0.0 && g_tiene_atr)
         objetivo = (ret >= InpTpAtr * g_atr / g_precio);
      if(g_barras >= InpHoldBars || objetivo)
        {
         salida   = true;
         g_en_pos = false;
        }
     }

   if(!g_en_pos && senal)
     {
      entrada     = true;
      g_en_pos    = true;
      g_precio    = iOpen(_Symbol, _Period, desp);
      g_tiene_atr = AtrSimpleEn(desp, InpAtrN, g_atr);
      g_barras    = 0;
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
   Print("CALE_80934e47: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ")");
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
