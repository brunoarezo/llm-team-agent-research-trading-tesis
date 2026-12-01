//+------------------------------------------------------------------+
//| INTR_ndx_1h_5cddf2b6.mq5                                         |
//| Martes debil en el Nasdaq 1h: compra la primera barra del dia    |
//| siguiente a un martes que cayo mas de umbral_martes por ciento,  |
//| si la volatilidad no esta disparada; suelta hold_bars barras     |
//| despues.                                                         |
//|                                                                  |
//| "EL MARTES" ES EL DIA ANTERIOR CON BARRAS                        |
//|   prev_day_dow y tue_return_pct salen de la serie de fechas      |
//|   unicas del indice, desplazada por POSICION: el dia anterior al |
//|   de la barra tiene que ser martes, y su retorno es el cierre de |
//|   su ultima barra contra el de la ultima del dia previo a el.    |
//|   Como la barra que decide es la primera de su dia, el dia       |
//|   anterior es el de la barra desp+1.                             |
//|                                                                  |
//| EL FILTRO DE VOLATILIDAD                                         |
//|   rolling_vol = std(ddof=1) de ventana_vol retornos de barra;    |
//|   su referencia es la MEDIANA de rolling_vol en las              |
//|   max(10 * ventana_vol, 1500) barras que terminan en la actual,  |
//|   con min_periods = ventana_vol: cuenta solo los valores no NaN. |
//|   vol_ratio = rolling_vol / mediana <= max_vol. El port lo       |
//|   recalcula entero, sin estado, solo cuando lo demas ya se       |
//|   cumple (una o dos veces por semana).                           |
//|                                                                  |
//| LA SALIDA ES entries.shift(hold_bars), POR POSICION              |
//|   Se recalcula la entrada cruda de la barra desp + hold_bars.    |
//|   Sin estado: no hace falta Calentar().                          |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES. La guarda queda.    |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input double   InpUmbralMartes = 0.2327121986995197;   // umbral_martes (por ciento)
input int      InpVentanaVol   = 207;                  // ventana_vol
input double   InpMaxVol       = 3.0545082735918405;   // max_vol
input int      InpHoldBars     = 12;                   // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_RETROCESO 200

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//--- vol_ratio del fuente en la barra `desp`.
bool RatioVol(const int desp, double &ratio)
  {
   int W = InpVentanaVol;
   if(W < 2) return(false);
   int A = MathMax(W * 10, 1500);                 // anual_window
   int disponibles = Bars(_Symbol, _Period) - desp;
   int m = MathMin(A + W, disponibles);
   if(m < W + 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, m, c) != m) return(false);   // ascendente: c[m-1] es la barra desp

   //--- r[k] = c[k] / c[k-1] - 1; r[0] no existe.
   double r[];
   ArrayResize(r, m);
   r[0] = 0.0;
   for(int k = 1; k < m; k++)
     {
      if(c[k - 1] <= 0.0) return(false);
      r[k] = c[k] / c[k - 1] - 1.0;
     }

   //--- rolling_vol en k necesita W retornos: k - W + 1 >= 1.
   int desde = MathMax(W, m - A);
   int nv = m - desde;
   if(nv < 1) return(false);
   double vol[];
   ArrayResize(vol, nv);
   for(int k = desde; k < m; k++)
     {
      double s = 0.0;
      for(int j = k - W + 1; j <= k; j++) s += r[j];
      double media = s / W;
      double v = 0.0;
      for(int j = k - W + 1; j <= k; j++) v += (r[j] - media) * (r[j] - media);
      vol[k - desde] = MathSqrt(v / (W - 1));
     }
   if(nv < W) return(false);                      // min_periods = ventana_vol

   double actual = vol[nv - 1];
   ArraySort(vol);
   double mediana = (nv % 2 == 1) ? vol[nv / 2] : (vol[nv / 2 - 1] + vol[nv / 2]) / 2.0;
   if(mediana == 0.0) return(false);
   ratio = actual / mediana;
   return(true);
  }

//--- entries del fuente en la barra `desp`.
bool EntradaCruda(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   datetime previa = iTime(_Symbol, _Period, desp + 1);
   if(t == 0 || previa == 0) return(false);          // sin dia anterior: NaN
   datetime dia_previo = DiaDe(previa);
   if(dia_previo == DiaDe(t)) return(false);         // no es la primera barra del dia

   MqlDateTime st;
   TimeToStruct(previa, st);
   if(st.day_of_week != 2) return(false);            // martes: pandas 1, MqlDateTime 2

   //--- Ultimo cierre del martes y del dia con barras anterior a el.
   double c1 = iClose(_Symbol, _Period, desp + 1);
   double c2 = 0.0;
   for(int s = desp + 2; s < desp + MAX_RETROCESO; s++)
     {
      datetime ts = iTime(_Symbol, _Period, s);
      if(ts == 0) return(false);
      if(DiaDe(ts) != dia_previo)
        {
         c2 = iClose(_Symbol, _Period, s);
         break;
        }
     }
   if(c1 <= 0.0 || c2 <= 0.0) return(false);
   double ret = (c1 / c2 - 1.0) * 100.0;
   if(!(ret < -InpUmbralMartes)) return(false);

   double ratio;
   if(!RatioVol(desp, ratio)) return(false);
   return(ratio <= InpMaxVol);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = EntradaCruda(1);
   bool salida  = EntradaCruda(1 + InpHoldBars);   // entries.shift(hold_bars)

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
