//+------------------------------------------------------------------+
//| BREA_xauusd_4h_82fb2d32.mq5                                      |
//| Ruptura del maximo de las 29 barras previas en el oro 4h con     |
//| filtro de calidad por la eficiencia del recorrido de Kaufman;    |
//| suelta cuando el cierre pierde el minimo de las 7 previas o al   |
//| agotarse el plazo de 60 barras.                                  |
//|                                                                  |
//| LOS DOS CANALES EXCLUYEN LA BARRA QUE DECIDE                     |
//|   `high.shift(1).rolling(29).max()` y `low.shift(1).rolling(7)   |
//|   .min()`: el maximo y el minimo se miden sobre las barras       |
//|   ANTERIORES a la que genera la senal, de ahi que el port copie  |
//|   desde el desplazamiento desp+1 y no desde desp.                |
//|                                                                  |
//| LA EFICIENCIA NaN VALE CERO, NO VACIO                            |
//|   `er = (net / path.replace(0, nan)).fillna(0.0)`: durante el    |
//|   calentamiento y en los tramos de recorrido nulo el ratio es    |
//|   0.0, no ausencia de dato. Con er_min = 0,366 eso siempre da    |
//|   calidad falsa, asi que el efecto es el mismo, pero se porta    |
//|   literal.                                                       |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES if / else, NO if / elif encadenado      |
//|   En la barra de entrada NO se mira la salida (bars_in_trade     |
//|   arranca en 0 y solo crece en las barras siguientes) y en la    |
//|   barra de salida NO se mira la entrada. `bars_in_trade >=       |
//|   hold_max` significa 60 barras DESPUES de la de entrada.        |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA QUE EL TESTER NO DISPARA   |
//|   El tester adelanta el arranque para tener historia y OnTick    |
//|   nunca corre sobre esas barras. Como la maquina de estados de   |
//|   arriba decide si una barra es candidata a entrada o a salida,  |
//|   arrancar plana donde Python venia dentro moveria las senales   |
//|   siguientes. Calentar() repite la misma evaluacion sobre toda   |
//|   la historia previa (acotada a InpDesde), sin operar.           |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpLookback = 29;                   // lookback
input int      InpErN      = 9;                    // er_n
input double   InpErMin    = 0.36598995458647793;  // er_min
input int      InpSalidaN  = 7;                    // salida_n
input int      InpHoldMax  = 60;                   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_dentro    = false;
int  g_barras    = 0;
bool g_caliente  = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo de los `n` altos ANTERIORES a `desp`.
bool MaxPrevio(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp + 1, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- Minimo de los `n` bajos ANTERIORES a `desp`.
bool MinPrevio(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp + 1, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//--- Efficiency Ratio de Kaufman en `desp`. Sin datos o con recorrido
//--- nulo devuelve 0.0, que es el fillna(0.0) del fuente.
double EficienciaKaufman(const int desp)
  {
   int total = InpErN + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(0.0);
   double neto = MathAbs(c[total - 1] - c[0]);
   double camino = 0.0;
   for(int k = 1; k < total; k++)
      camino += MathAbs(c[k] - c[k - 1]);
   if(camino == 0.0) return(0.0);
   return(neto / camino);
  }

//+------------------------------------------------------------------+
//| Toda la logica de una barra cerrada. Actualiza la maquina de     |
//| estados y devuelve sus dos senales. Sirve igual para la barra 1  |
//| en cada tick y para el repaso de la historia.                    |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double max_prev = 0.0, min_prev = 0.0;
   bool hay_max = MaxPrevio(desp, InpLookback, max_prev);
   bool hay_min = MinPrevio(desp, InpSalidaN, min_prev);

   double er = EficienciaKaufman(desp);

   bool ruptura  = hay_max && (c1 > max_prev);
   bool calidad  = (er >= InpErMin);
   bool cruda    = ruptura && calidad;
   bool arrastre = hay_min && (c1 < min_prev);

   if(!g_dentro)
     {
      if(cruda)
        {
         entrada = true;
         g_dentro = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if(arrastre || g_barras >= InpHoldMax)
        {
         salida = true;
         g_dentro = false;
         g_barras = 0;
        }
     }
   return(true);
  }

//--- Repasa la historia previa a la barra 1 sin operar, acotada a
//--- InpDesde: en la etapa 2 el broker tiene historia anterior al parquet.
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
   Print("BREA_82fb2d32: calentamiento sobre ", repasadas, " barras previas");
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
