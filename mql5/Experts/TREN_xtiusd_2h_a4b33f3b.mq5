//+------------------------------------------------------------------+
//| TREN_xtiusd_2h_a4b33f3b.mq5                                      |
//| Momentum normalizado del crudo 2h: entra con el impulso de       |
//| mom_n barras sobre m_in desviaciones, cierre sobre la media de   |
//| ma_trend y la volatilidad no disparada frente a su media larga.  |
//| Sale con el impulso bajo -m_in o el cierre en la media o debajo. |
//|                                                                  |
//| EL IMPULSO SE NORMALIZA CON LA VOLATILIDAD DE pct_change         |
//|   m = (close - close.shift(mom_n)) / (vol * sqrt(mom_n)), con    |
//|   vol = pct_change().rolling(vol_n).std() (ddof=1, retornos      |
//|   simples, no logaritmicos). Divisor cero -> NaN -> sin senal.   |
//|                                                                  |
//| LA MEDIA LARGA DE VOLATILIDAD ES DE 10 * vol_n VOLATILIDADES     |
//|   `vol.rolling(10 * vol_n).mean()`, con min_periods completo:    |
//|   hacen falta 10*vol_n + vol_n cierres. vol_ratio <= vol_cap     |
//|   (con igual). Todo se recalcula en cada barra con una sola      |
//|   CopyClose; no hay estado.                                      |
//|                                                                  |
//| `valid` EXIGE m, LA MEDIA Y vol_ratio A LA VEZ, TAMBIEN EN LA    |
//| SALIDA: sin las 10*vol_n + vol_n + 1 barras no hay salida.       |
//|                                                                  |
//| LA MEDIA DE TENDENCIA SE SUMA CON COMPENSACION (Kahan)           |
//|   pandas suma la media movil con compensacion. El 2025-02-20     |
//|   04:00 el cierre (71,81) es EXACTAMENTE la media: la suma       |
//|   ingenua da 71,80999999999999, convierte la salida (<=) en      |
//|   entrada (>) y desempareja 2 operaciones de 1095. Con Kahan,    |
//|   replicado en Python: 0 entradas y 0 salidas distintas.         |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (medido en Python).  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMomN    = 23;                    // mom_n
input int      InpVolN    = 26;                    // vol_n
input double   InpMIn     = 2.342562184148573;     // m_in
input int      InpMaTrend = 27;                    // ma_trend
input double   InpVolCap  = 2.661189910376179;     // vol_cap
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Desviacion muestral (ddof=1) de los retornos simples r[fin-n+1..fin].
double DesvioMuestral(const double &r[], const int fin, const int n)
  {
   double suma = 0.0;
   for(int k = fin - n + 1; k <= fin; k++) suma += r[k];
   double media = suma / n;
   double acum = 0.0;
   for(int k = fin - n + 1; k <= fin; k++) acum += (r[k] - media) * (r[k] - media);
   return(MathSqrt(acum / (n - 1)));
  }

//--- Calcula las dos senales de la barra `desp`. Falso si `valid` no se
//--- cumple (faltan barras, o algun divisor es cero).
bool Senales(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   int largo = 10 * InpVolN;                 // ventana de la media larga
   int total = largo + InpVolN;              // cierres necesarios
   int alcance = MathMax(total, MathMax(InpMomN + 1, InpMaTrend));

   datetime t0 = iTime(_Symbol, _Period, desp + alcance - 1);
   if(t0 <= 0 || t0 < InpDesde) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, alcance, c) != alcance) return(false);
   int u = alcance - 1;                      // indice de la barra desp (ascendente)

   //--- Retornos simples: r[j] = c[j] / c[j-1] - 1.
   double r[];
   ArrayResize(r, alcance);
   r[0] = 0.0;
   for(int j = 1; j <= u; j++)
     {
      if(c[j - 1] <= 0.0) return(false);
      r[j] = c[j] / c[j - 1] - 1.0;
     }

   //--- Volatilidades de las `largo` barras que terminan en desp.
   double suma_vol = 0.0, vol_actual = 0.0;
   for(int j = u - largo + 1; j <= u; j++)
     {
      double v = DesvioMuestral(r, j, InpVolN);
      suma_vol += v;
      if(j == u) vol_actual = v;
     }
   double vol_media_larga = suma_vol / largo;
   if(vol_media_larga == 0.0) return(false);
   double vol_ratio = vol_actual / vol_media_larga;

   double divisor = vol_actual * MathSqrt((double)InpMomN);
   if(divisor == 0.0) return(false);
   double m = (c[u] - c[u - InpMomN]) / divisor;

   //--- Media de tendencia con suma compensada.
   double s = 0.0, comp = 0.0;
   for(int j = u - InpMaTrend + 1; j <= u; j++)
     {
      double y = c[j] - comp;
      double t = s + y;
      comp = (t - s) - y;
      s = t;
     }
   double sma = s / InpMaTrend;

   double cl = c[u];
   double m_out = -InpMIn;
   entrada = (m > InpMIn) && (cl > sma) && (vol_ratio <= InpVolCap);
   salida  = (m < m_out) || (cl <= sma);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = false, salida = false;
   Senales(1, entrada, salida);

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
