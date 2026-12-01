//+------------------------------------------------------------------+
//| SEAS_xtiusd_1h_f40f8731.mq5                                      |
//| Estacionalidad de dia de la semana en el WTI: compra la barra con |
//| dow == dow_entry y hour == hour_entry si el cierre esta por       |
//| encima de su media de tendencia con un margen minimo. Sale         |
//| exactamente hold_bars barras despues de la ultima entrada.         |
//|                                                                   |
//| LA SALIDA ES UN PULSO EXACTO, NO UN CONTADOR >=                   |
//|   `(i - last_entry_idx) == hold_bars`: dispara una sola vez,       |
//|   hold_bars barras despues de la entrada MAS RECIENTE. Si hay una  |
//|   entrada nueva antes de que llegue ese bar, last_entry_idx se      |
//|   reescribe y la salida programada anterior nunca llega a ocurrir  |
//|   (queda reemplazada por la cuenta de la nueva entrada).            |
//|                                                                   |
//| gap_pct USA LA MEDIA DE TENDENCIA, NO EL ATR                       |
//|   `(close - trend_ma) / trend_ma * 100`, con trend_ma de ventana   |
//|   trend_filter (incluye la barra actual, sin shift).                |
//|                                                                   |
//| EL CONTADOR DE BARRAS SE CALIENTA CON LA HISTORIA PREVIA           |
//|   g_contador y g_ultima_entrada son relativos (solo importa la     |
//|   diferencia), pero deben avanzar sin huecos: Calentar() repasa    |
//|   EvaluarBarra sobre [InpDesde, barra 1) antes del primer OnTick.   |
//|                                                                   |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDowEntry     = 4;                     // dow_entry
input int      InpHourEntry    = 17;                    // hour_entry
input int      InpTrendFilter  = 86;                     // trend_filter
input int      InpHoldBars     = 6;                       // hold_bars
input double   InpMinGap       = 0.12636655945645509;    // min_gap
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

long g_contador       = 0;
long g_ultima_entrada = -2000000000;
bool g_calentado      = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

bool CondicionEntrada(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   int dow = (st.day_of_week + 6) % 7;   // lunes=0 ... domingo=6, como pandas
   if(dow != InpDowEntry || st.hour != InpHourEntry)
      return(false);

   double cl = iClose(_Symbol, _Period, desp);
   double ma = 0.0;
   if(cl <= 0.0 || !Media(desp, InpTrendFilter, ma) || ma == 0.0)
      return(false);

   double gap = (cl - ma) / ma * 100.0;
   return((cl > ma) && (gap >= InpMinGap));
  }

//--- Una barra del bucle del fuente: actualiza last_entry_idx PRIMERO
//--- si hay entrada, y recien despues comprueba el pulso de salida.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   g_contador++;

   entrada = CondicionEntrada(desp);
   if(entrada)
      g_ultima_entrada = g_contador;

   salida = (g_ultima_entrada > -1000000000) &&
            ((g_contador - g_ultima_entrada) == (long)InpHoldBars);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
      repasadas++;
     }
   Print("SEAS_xtiusd_f40f8731: calentamiento sobre ", repasadas, " barras previas");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_calentado)
     {
      Calentar();
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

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
