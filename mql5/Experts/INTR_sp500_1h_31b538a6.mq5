//+------------------------------------------------------------------+
//| INTR_sp500_1h_31b538a6.mq5                                       |
//| Port de "Prima de fin de semana en sp500 1h: compra del viernes  |
//| y cierre del lunes".                                             |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA ENTRADA SE EMITE EN TODAS LAS BARRAS TARDIAS DEL VIERNES      |
//|   `is_friday & hour >= entry_hour & close > sma`: no hay         |
//|   deduplicado por dia. Medido: 2.997 entradas crudas para 304    |
//|   operaciones. El motor solo actua en la primera de cada tramo;  |
//|   la mascara es la que es y se replica cruda.                    |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA DESPLAZADA hold_bars                     |
//|   `exits = entries.shift(hold_bars)`. Buffer circular. Como las  |
//|   entradas se repiten cada hora del viernes, las salidas tambien |
//|   se repiten; el arnes solo cierra si hay posicion.              |
//|                                                                  |
//| ENTRADAS Y SALIDAS SON CRUDAS                                    |
//|   Conflictos medidos (entrada y salida en la misma barra): 0.    |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpEntryHour = 12;                  // hora minima del viernes (entry_hour)
input int      InpHoldBars  = 31;                  // barras hasta la salida (hold_bars)
input int      InpTrendN    = 191;                 // media de tendencia (trend_n)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define MAX_HOLD 64

CTesisArnes arnes;

// Buffer circular con las ultimas `hold_bars` entradas.
bool historial[MAX_HOLD];
int  cursor = 0;

int OnInit()
  {
   for(int i = 0; i < MAX_HOLD; i++) historial[i] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   if(t == 0 || cierre == 0.0)
      return;

   MqlDateTime d;
   TimeToStruct(t, d);
   int dow = (d.day_of_week + 6) % 7;      // pandas: 0 = lunes, 4 = viernes

   bool entrada = false;
   if(dow == 4 && d.hour >= InpEntryHour)
     {
      double sma;
      if(MediaCierres(1, InpTrendN, sma) && cierre > sma)
         entrada = true;
     }

   // `exits = entries.shift(hold_bars)`: la de hace exactamente hold_bars.
   int atras = (cursor - InpHoldBars + MAX_HOLD * 2) % MAX_HOLD;
   bool salida = historial[atras];

   historial[cursor] = entrada;
   cursor = (cursor + 1) % MAX_HOLD;

   //--- Conflicto: 0 barras medidas. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
