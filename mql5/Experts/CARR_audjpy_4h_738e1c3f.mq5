//+------------------------------------------------------------------+
//| CARR_audjpy_4h_738e1c3f.mq5                                      |
//| Carry intrasemanal en el cruce aussie-yen: entra en la primera   |
//| barra del lunes que cierre sobre la media de 60 y devenga hasta  |
//| el jueves, con parada por ATR y tope de 30 barras.               |
//|                                                                  |
//| LOS DIAS SON LOS DE PANDAS: LUNES 0                              |
//|   `df.index.dayofweek`. El day_of_week de MqlDateTime cuenta     |
//|   domingo 0, de ahi el (d+6)%7. Con dow_entrada=0 el dia de      |
//|   entrada es el lunes (0) y el de salida es siempre el jueves    |
//|   (3), fijo en el fuente.                                        |
//|                                                                  |
//| LA ENTRADA CAE EN LA PRIMERA BARRA DEL LUNES QUE CUMPLA          |
//|   La condicion se evalua en TODAS las barras del lunes, pero la  |
//|   maquina de estados solo deja entrar estando plana, asi que de  |
//|   hecho entra en la primera de las seis barras del lunes con     |
//|   cierre por encima de la media. No hay deduplicado por dia.     |
//|                                                                  |
//| LA PARADA USA EL ATR DE LA BARRA EN CURSO, NO EL DE LA ENTRADA   |
//|   `stop_level = entry_price - atr_mult * atr[i]`: solo el precio |
//|   de entrada se congela; el ATR se recalcula barra a barra. Sin  |
//|   ATR el fuente pone -inf, es decir, la parada no salta. Media   |
//|   SIMPLE del True Range de 27 barras, nunca iATR.                |
//|                                                                  |
//| EL ESTADO SE CALIENTA: el tester adelanta el arranque y no       |
//|   dispara OnTick sobre esa historia; si Python venia dentro y el |
//|   port arranca plano, las senales siguientes se desplazan.       |
//|   Calentar() repasa la historia previa acotada a InpDesde.       |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpSmaPeriodo = 60;                   // sma_periodo
input int      InpAtrPeriodo = 27;                   // atr_periodo
input double   InpAtrMult    = 3.5888081107948016;   // atr_mult
input int      InpHoldMax    = 30;                   // hold_max
input int      InpDowEntrada = 0;                    // dow_entrada
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define DOW_SALIDA 3   // jueves, fijo en el fuente

CTesisArnes arnes;

bool   g_dentro = false;
double g_p_ent  = 0.0;
int    g_barras = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int DowDe(const datetime t)
  {
   MqlDateTime st;
   TimeToStruct(t, st);
   return((st.day_of_week + 6) % 7);   // lunes 0, como pandas
  }

//--- Media simple del cierre de `n` barras terminando en `desp`.
bool MediaCierre(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += c[k];
   salida = suma / n;
   return(true);
  }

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

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   int dow = DowDe(t);
   double sma = 0.0, atr = 0.0;
   bool hay_sma = MediaCierre(desp, InpSmaPeriodo, sma);
   bool hay_atr = AtrMediaSimple(desp, InpAtrPeriodo, atr);

   int dow_entrada = (InpDowEntrada == 0) ? 0 : 1;

   if(!g_dentro)
     {
      if(hay_sma && hay_atr && dow == dow_entrada && c1 > sma)
        {
         entrada = true;
         g_dentro = true;
         g_p_ent  = c1;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      //--- Sin ATR el fuente usa -inf: la parada no salta.
      bool golpe   = hay_atr && (c1 < (g_p_ent - InpAtrMult * atr));
      bool agenda  = (dow == DOW_SALIDA);
      bool plazo   = (g_barras >= InpHoldMax);
      if(golpe || agenda || plazo)
        {
         salida = true;
         g_dentro = false;
         g_p_ent  = 0.0;
         g_barras = 0;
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
   Print("CARR_738e1c3f: calentamiento sobre ", repasadas, " barras previas");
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
