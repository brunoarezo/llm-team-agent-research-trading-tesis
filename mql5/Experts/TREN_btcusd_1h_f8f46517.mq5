//+------------------------------------------------------------------+
//| TREN_btcusd_1h_f8f46517.mq5                                      |
//| Ruptura de Donchian sobre maximos en btcusd 1h, con filtro de    |
//| tendencia (cierre sobre la media de sma_n) y de volatilidad (el  |
//| rango percentil de la volatilidad realizada por debajo de        |
//| vol_pct). Sale por ruptura del minimo de salida_n barras o por   |
//| perdida de la media.                                             |
//|                                                                  |
//| LOS CANALES EXCLUYEN LA BARRA QUE DECIDE; LA MEDIA LA INCLUYE    |
//|   `high.rolling(donchian_n).max().shift(1)` y                    |
//|   `low.rolling(salida_n).min().shift(1)`: ventanas que terminan  |
//|   en desp+1. `close.rolling(sma_n).mean()` termina en desp.      |
//|                                                                  |
//| EL RANGO PERCENTIL ES rank(pct=True), METODO "average"           |
//|   `realized_vol.rolling(500, min_periods=vol_n).apply(           |
//|   lambda x: pd.Series(x).rank(pct=True).iloc[-1])`: la ventana   |
//|   de 500 barras INCLUYE la barra que decide; los vacios (las     |
//|   primeras vol_n barras sin volatilidad) ocupan sitio en la      |
//|   ventana pero no cuentan ni en el rango ni en el denominador.   |
//|   Rango = menores + (iguales + 1) / 2, con iguales contando a la |
//|   propia; se divide por los validos. Hacen falta vol_n validos.  |
//|                                                                  |
//| LA VOLATILIDAD ES MUESTRAL (ddof=1) SOBRE LOG-RETORNOS           |
//|   vol_n retornos, vol_n + 1 cierres. Calculada a dos pasadas;    |
//|   replicado en Python contra pandas: 0 entradas distintas.       |
//|                                                                  |
//| EL ANILLO DE VOLATILIDADES ES ESTADO: SE CALIENTA                |
//|   Reconstruir() repasa la historia desde InpDesde hasta la barra |
//|   2 (el tester adelanta el arranque sin OnTick). Una barra cuya  |
//|   ventana de cierres empieza antes de InpDesde empuja un vacio,  |
//|   como el NaN del inicio del dataset en Python.                  |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (medido en Python).  |
//|   La guarda queda igual por regla.                               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpDonchianN = 150;                 // donchian_n
input int      InpSmaN      = 347;                 // sma_n
input int      InpVolN      = 37;                  // vol_n
input double   InpVolPct    = 84.50515164820348;   // vol_pct
input int      InpSalidaN   = 33;                  // salida_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define VENTANA_RANGO 500

CTesisArnes arnes;

double   g_vol[VENTANA_RANGO];
int      g_n_vol  = 0;      // casillas ocupadas (vacios incluidos), tope 500
int      g_cur    = 0;      // proxima casilla a escribir
double   g_ultima_vol = 0.0;
datetime g_ultima = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Desviacion muestral de los InpVolN log-retornos que terminan en
//--- `desp`. Falso si algun cierre necesario es anterior a InpDesde.
bool VolRealizada(const int desp, double &salida)
  {
   int n = InpVolN;
   datetime t0 = iTime(_Symbol, _Period, desp + n);
   if(t0 <= 0 || t0 < InpDesde) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n + 1, c) != n + 1) return(false);
   double r[];
   ArrayResize(r, n);
   double suma = 0.0;
   for(int k = 0; k < n; k++)
     {
      if(c[k] <= 0.0 || c[k + 1] <= 0.0) return(false);
      r[k] = MathLog(c[k + 1] / c[k]);
      suma += r[k];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int k = 0; k < n; k++) acum += (r[k] - media) * (r[k] - media);
   salida = MathSqrt(acum / (n - 1));
   return(true);
  }

//--- Empuja la volatilidad de `desp` (o un vacio) en el anillo.
void Empujar(const int desp)
  {
   double v = 0.0;
   if(!VolRealizada(desp, v)) v = TESIS_VACIO;
   g_vol[g_cur] = v;
   g_cur = (g_cur + 1) % VENTANA_RANGO;
   if(g_n_vol < VENTANA_RANGO) g_n_vol++;
   g_ultima_vol = v;
  }

//--- rank(pct=True).iloc[-1] * 100 de la ultima volatilidad empujada.
bool RangoPct(double &salida)
  {
   double actual = g_ultima_vol;
   if(EsVacio(actual)) return(false);
   int validos = 0, menores = 0, iguales = 0;
   for(int k = 0; k < g_n_vol; k++)
     {
      double v = g_vol[k];
      if(EsVacio(v)) continue;
      validos++;
      if(v < actual) menores++;
      else if(v == actual) iguales++;
     }
   if(validos < InpVolN) return(false);
   double rango = menores + (iguales + 1) / 2.0;
   salida = rango / validos * 100.0;
   return(true);
  }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

void Reconstruir(void)
  {
   g_n_vol = 0;
   g_cur   = 0;
   g_ultima_vol = TESIS_VACIO;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
      Empujar(d);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   Empujar(1);

   double cl = iClose(_Symbol, _Period, 1);
   if(cl <= 0.0)
      return;

   double dh = 0.0, dl = 0.0, sma = 0.0, pct = 0.0;
   bool hay_dh  = MaxAltos(2, InpDonchianN, dh);
   bool hay_dl  = MinBajos(2, InpSalidaN, dl);
   bool hay_sma = Media(1, InpSmaN, sma);
   bool hay_pct = RangoPct(pct);

   bool entrada = hay_dh && hay_sma && hay_pct
                  && (cl > dh) && (cl > sma) && (pct < InpVolPct);
   bool salida  = (hay_dl && cl < dl) || (hay_sma && cl < sma);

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
