//+------------------------------------------------------------------+
//| OVER_ndx_1h_319b9b72.mq5                                         |
//| Prima de sobrenoche del Nasdaq: compra la barra de hora_cierre   |
//| si cerro en la parte alta de su rango y el dia va en positivo;   |
//| suelta exactamente hold_bars barras despues.                     |
//|                                                                  |
//| ENTRADAS Y SALIDAS SON MASCARAS CRUDAS                           |
//|   `exits = entries.shift(hold_bars)`: cada SENAL de entrada      |
//|   genera una salida hold_bars barras despues, haya abierto el    |
//|   motor o no. 531 entradas y 530 salidas para 444 operaciones:   |
//|   una salida puede cerrar una posicion abierta por OTRA senal    |
//|   mas reciente. Por eso el port guarda las ultimas hold_bars     |
//|   senales en un anillo y no un contador ligado a la posicion.    |
//|   Conflictos segun el .md: 0. La guarda queda igual.             |
//|                                                                  |
//| LA APERTURA DE SESION ES EL OPEN DE LA PRIMERA BARRA DEL DIA     |
//|   `groupby(date)["open"].transform("first")`: dia natural del    |
//|   indice (UTC del parquet), no sesion de contado. Se busca hacia |
//|   atras desde la barra 1 mientras la fecha coincida: no depende  |
//|   de haber visto la primera barra del dia.                       |
//|                                                                  |
//| LA POSICION EN EL RANGO LLEVA UN EPSILON, NO UN CASO ESPECIAL    |
//|   `(close - low) / (rng + 1e-9)`: con rango nulo vale 0. Es      |
//|   `>=` contra umbral_pos.                                        |
//|                                                                  |
//| LA HORA ES LA DE LA BARRA (iTime), la misma marca sembrada en la |
//| etapa 1; en la etapa 2 es la del servidor (decisions/0109).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraCierre = 16;                  // hora_cierre
input double   InpUmbralPos  = 0.7647806692733242;  // umbral_pos
input int      InpHoldBars   = 38;                  // hold_bars
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

#define EPS_RANGO 1e-9

CTesisArnes arnes;

//--- Anillo con las ultimas hold_bars senales de entrada.
bool g_senales[];
int  g_cursor = 0;
long g_vistas = 0;

int OnInit()
  {
   ArrayResize(g_senales, MathMax(InpHoldBars, 1));
   ArrayInitialize(g_senales, false);
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Open de la primera barra del mismo dia natural que la barra `desp`.
bool AperturaSesion(const int desp, double &salida)
  {
   datetime t1 = iTime(_Symbol, _Period, desp);
   if(t1 == 0) return(false);
   long dia = (long)t1 / 86400;
   int k = desp;
   for(int paso = 0; paso < 64; paso++)
     {
      datetime tk = iTime(_Symbol, _Period, k + 1);
      if(tk == 0 || (long)tk / 86400 != dia) break;
      k++;
     }
   salida = iOpen(_Symbol, _Period, k);
   return(salida > 0.0);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   double pos = (cierre - bajo) / ((alto - bajo) + EPS_RANGO);

   double apertura = 0.0;
   bool hay_apertura = AperturaSesion(1, apertura);
   bool dia_positivo = hay_apertura && (cierre / apertura - 1.0) > 0.0;

   bool entrada = (t.hour == InpHoraCierre) && (pos >= InpUmbralPos) && dia_positivo;

   //--- exits = entries.shift(hold_bars): la senal de hace hold_bars barras.
   bool salida = false;
   if(InpHoldBars > 0)
     {
      if(g_vistas >= InpHoldBars)
         salida = g_senales[g_cursor];
      g_senales[g_cursor] = entrada;
      g_cursor = (g_cursor + 1) % InpHoldBars;
     }
   g_vistas++;

   //--- Conflicto: 0 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
