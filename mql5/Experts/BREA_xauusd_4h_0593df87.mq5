//+------------------------------------------------------------------+
//| BREA_xauusd_4h_0593df87.mq5                                      |
//| Ruptura del canal de don_n barras en el oro 4h con filtro de     |
//| rango previo contenido; suelta al perder el minimo de salida_n   |
//| barras o a las hold_max barras de tenencia.                      |
//|                                                                  |
//| TODO EL FILTRO ESTA DESPLAZADO UNA BARRA                         |
//|   highest_prior, lowest_prior, atr_prior y lowest_exit llevan    |
//|   shift(1): la barra que decide NUNCA entra en su propio canal   |
//|   ni en su propia medida de volatilidad. El port empieza cada    |
//|   ventana en desp+1.                                             |
//|                                                                  |
//| salida_n SE RECORTA A don_n - 1                                  |
//|   eff_salida_n = min(salida_n, max(don_n - 1, 1)). Con los       |
//|   best_params (3 y 10) no recorta, pero el port mantiene la      |
//|   formula por si el driver pasara otros valores.                 |
//|                                                                  |
//| EL ATR ES DE MEDIA SIMPLE, NUNCA iATR                            |
//|   tr.rolling(atr_n).mean(). Con atr_prior en cero el cociente    |
//|   range_ratio es infinito (rango > 0, contained falso) o NaN     |
//|   (rango = 0, valid falso y tampoco hay salida): los dos bordes  |
//|   se replican aparte.                                            |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES LA DEL FUENTE Y SE CALIENTA             |
//|   El fuente recorre barra a barra con in_position y bars_held;   |
//|   bars_held sube en TODA barra con posicion abierta, aunque los  |
//|   indicadores sean NaN. El tester adelanta el arranque unas 100  |
//|   barras sin disparar OnTick, asi que Calentar() repasa esa      |
//|   historia (acotada a InpDesde) sin operar.                      |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDonN     = 10;                  // don_n
input int      InpAtrN     = 5;                   // atr_n
input double   InpRangoMax = 19.898416680879045;  // rango_max
input int      InpSalidaN  = 3;                   // salida_n
input int      InpHoldMax  = 60;                  // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_caliente  = false;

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

//+------------------------------------------------------------------+
//| Evalua la barra cerrada `desp` y avanza la maquina de estados.   |
//| Devuelve falso solo si la barra no existe.                       |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   int eff = InpSalidaN;
   int tope = MathMax(InpDonN - 1, 1);
   if(eff > tope) eff = tope;

   //--- Canal y rango previos: ventana de don_n barras que TERMINA en desp+1.
   double h[], l[];
   bool hay_canal = (InpDonN > 0)
                    && (CopyHigh(_Symbol, _Period, desp + 1, InpDonN, h) == InpDonN)
                    && (CopyLow(_Symbol,  _Period, desp + 1, InpDonN, l) == InpDonN);

   double le[];
   bool hay_salida = (eff > 0)
                     && (CopyLow(_Symbol, _Period, desp + 1, eff, le) == eff);

   double atr_prior = 0.0;
   bool hay_atr = AtrSimpleEn(desp + 1, InpAtrN, atr_prior);

   bool re = false, rx = false;
   if(hay_canal && hay_salida && hay_atr)
     {
      double hi = h[ArrayMaximum(h)];
      double lo = l[ArrayMinimum(l)];
      double rango = hi - lo;

      //--- range_ratio = range_prior / atr_prior.
      bool ratio_nan = false, ratio_inf = false;
      double ratio = 0.0;
      if(atr_prior == 0.0)
        {
         if(rango == 0.0) ratio_nan = true;    // 0/0 -> NaN, valid falso
         else             ratio_inf = true;    // inf, contained falso
        }
      else
         ratio = rango / atr_prior;

      if(!ratio_nan)
        {
         bool contenido = (!ratio_inf) && (ratio < InpRangoMax);
         double lexit = le[ArrayMinimum(le)];
         re = (c1 > hi) && contenido;
         rx = (c1 < lexit);
        }
     }

   //--- Maquina de estados del fuente: bars_held sube en toda barra con
   //--- posicion abierta, tenga o no indicadores validos.
   if(!g_en_pos)
     {
      if(re)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if(rx || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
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
   Print("BREA_0593df87: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ", barras ", g_barras, ")");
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
