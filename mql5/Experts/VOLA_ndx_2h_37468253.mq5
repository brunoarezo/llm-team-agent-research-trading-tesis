//+------------------------------------------------------------------+
//| VOLA_ndx_2h_37468253.mq5                                         |
//| Venta de prima de volatilidad en el Nasdaq: compra cuando el     |
//| rango verdadero esta comprimido frente a la volatilidad de       |
//| cierre a cierre (percentil movil bajo) y el cierre esta sobre su |
//| media; sale cuando el percentil vuelve a subir o por plazo.      |
//|                                                                  |
//| EL RATIO DE COMPRESION                                           |
//|   atr(n_atr) / (std(pct_change, n_atr) * close), con ATR media   |
//|   SIMPLE del TR (no iATR) y std MUESTRAL (ddof=1, la de pandas). |
//|   std*close == 0 da NaN (`replace(0, nan)`).                     |
//|                                                                  |
//| EL PERCENTIL ES rolling(n_rank).rank(pct=True)                   |
//|   Rango PROMEDIO en empates, la propia barra incluida, dividido  |
//|   por n_rank: (menores + (iguales + 1) / 2) / n_rank, donde      |
//|   `iguales` cuenta a la propia barra. Exige las n_rank ventanas  |
//|   validas (min_periods = n_rank): un NaN en la ventana da NaN.   |
//|                                                                  |
//| `valid` (percentil y media no NaN) condiciona TAMBIEN la salida  |
//|   por senal; la salida por plazo no depende de el.               |
//|                                                                  |
//| MAQUINA DE ESTADOS if/else: 0 conflictos medidos en Python.      |
//| Estado propio (posicion, barras): Calentar() desde InpDesde.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNAtr          = 49;                   // n_atr
input double   InpPctCompresion = 0.3824060461142463;   // pct_compresion
input double   InpPctSalida     = 0.4706454831975713;   // pct_salida
input int      InpNRank         = 292;                  // n_rank
input int      InpHoldMax       = 40;                   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_posicion = false;
int  g_barras      = 0;
bool g_caliente    = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Percentil del ratio y media de cierres en la barra `desp`.
//--- Falso si cualquiera es NaN (`valid` del fuente).
//---
//--- Orden ASCENDENTE de Copy* sin ArraySetAsSeries (decisions/0165):
//--- c[nc-1] es la barra `desp`. Se copian n_rank + n_atr cierres: el
//--- ratio mas viejo de la ventana necesita n_atr retornos, o sea
//--- n_atr + 1 cierres, y su TR mas viejo, el cierre previo.
bool Percentil(const int desp, double &pct, double &sma)
  {
   int nc = InpNRank + InpNAtr;
   double h[], l[], c[];
   if(CopyClose(_Symbol, _Period, desp, nc, c) != nc) return(false);
   int nh = nc - 1;            // barras con TR: todas menos la mas vieja
   if(CopyHigh(_Symbol, _Period, desp, nh, h) != nh) return(false);
   if(CopyLow(_Symbol,  _Period, desp, nh, l) != nh) return(false);

   //--- tr[k] es la barra de c[k+1]; su cierre previo es c[k].
   double tr[];
   ArrayResize(tr, nh);
   for(int k = 0; k < nh; k++)
     {
      double p = c[k];
      tr[k] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }

   double ratio[];
   ArrayResize(ratio, InpNRank);
   double rets[];
   ArrayResize(rets, InpNAtr);
   for(int r = 0; r < InpNRank; r++)
     {
      int ci = r + InpNAtr;    // indice en c[] de la barra del ratio r
      //--- n_atr retornos simples que terminan en ci
      double suma = 0.0;
      for(int k = 0; k < InpNAtr; k++)
        {
         int j = ci - InpNAtr + 1 + k;
         if(c[j - 1] == 0.0) return(false);
         rets[k] = c[j] / c[j - 1] - 1.0;
         suma += rets[k];
        }
      double media = suma / InpNAtr;
      double sq = 0.0;
      for(int k = 0; k < InpNAtr; k++) { double d = rets[k] - media; sq += d * d; }
      double escala = MathSqrt(sq / (InpNAtr - 1)) * c[ci];
      if(escala == 0.0) return(false);          // replace(0, nan): la ventana queda NaN

      //--- ATR: los n_atr TR que terminan en la barra ci (tr[ci-1]).
      double suma_tr = 0.0;
      for(int k = ci - InpNAtr; k < ci; k++) suma_tr += tr[k];
      ratio[r] = (suma_tr / InpNAtr) / escala;
     }

   double actual = ratio[InpNRank - 1];
   int menores = 0, iguales = 0;
   for(int r = 0; r < InpNRank; r++)
     {
      if(ratio[r] < actual) menores++;
      else if(ratio[r] == actual) iguales++;
     }
   pct = (menores + (iguales + 1) / 2.0) / InpNRank;

   double suma_c = 0.0;
   for(int k = nc - InpNAtr; k < nc; k++) suma_c += c[k];
   sma = suma_c / InpNAtr;
   return(true);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double pct = 0.0, sma = 0.0;
   bool valid = Percentil(desp, pct, sma);

   if(!g_en_posicion)
     {
      if(valid && pct < InpPctCompresion && c1 > sma)
        {
         entrada = true;
         g_en_posicion = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if((valid && pct > InpPctSalida) || g_barras >= InpHoldMax)
        {
         salida = true;
         g_en_posicion = false;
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
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("VOLA_37468253: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
         g_en_posicion, ")");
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
   if(!Procesar(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras medidas en Python. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
