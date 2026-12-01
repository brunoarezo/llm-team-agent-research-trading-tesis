//+------------------------------------------------------------------+
//| TREN_xauusd_1h_b94c574a.mq5                                      |
//| Port de "Freno de exposicion por estres para el seguimiento de   |
//| tendencia en el oro: participar en la ruptura solo cuando la      |
//| volatilidad realizada no esta en su decil alto".                  |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL CANAL INCLUYE LA BARRA QUE DECIDE                              |
//|   `close.rolling(n_canal).max()` SIN `.shift(1)`, y la entrada es |
//|   `close >= channel_high`: dispara cuando el cierre ES el maximo  |
//|   de la ventana. Con el canal desplazado seria otra estrategia.   |
//|                                                                  |
//| EL PERCENTIL CUENTA CON <=, Y SE CUENTA A SI MISMO                |
//|   `(valid <= last).mean()` sobre la ventana que TERMINA en la     |
//|   barra actual: su valor minimo es 1/n_pct, nunca cero. Con < el  |
//|   umbral se desplaza en toda barra con volatilidades repetidas.   |
//|                                                                  |
//| LA SALIDA POR ESTRES USA 0,95 FIJO                                |
//|   No es `umbral_pct`: son dos umbrales distintos, uno de entrada  |
//|   (0,796) y otro de salida (0,95) escrito a mano en el fuente.    |
//|                                                                  |
//| LA DESVIACION ES MUESTRAL (ddof=1), como toda `.std()` de pandas. |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCanal    = 49;                   // canal de ruptura
input int      InpNVol      = 11;                   // ventana de la volatilidad
input int      InpNPct      = 173;                  // ventana del percentil
input double   InpUmbralPct = 0.7959616104139149;   // percentil maximo para entrar
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

// Escrito a mano en el fuente, no es un parametro.
#define ESTRES_SALIDA 0.95

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Desviacion muestral de los log-retornos de las `InpNVol` barras   |
//| que TERMINAN en `desplaz`.                                        |
//+------------------------------------------------------------------+
bool VolRealizada(const int desplaz, double &salida)
  {
   int n = InpNVol;
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, n + 1, c) != n + 1)
      return(false);
   double r[];
   ArrayResize(r, n);
   double suma = 0.0;
   for(int i = 0; i < n; i++)
     {
      if(c[i] <= 0.0 || c[i + 1] <= 0.0) return(false);
      r[i] = MathLog(c[i + 1] / c[i]);
      suma += r[i];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int i = 0; i < n; i++) acum += (r[i] - media) * (r[i] - media);
   salida = MathSqrt(acum / (n - 1));   // ddof=1
   return(true);
  }

//+------------------------------------------------------------------+
//| Rango percentil de la volatilidad de `desplaz` dentro de las      |
//| `InpNPct` que terminan en ella. Cuenta con <=, incluida ella.     |
//+------------------------------------------------------------------+
bool PercentilVol(const int desplaz, double &salida)
  {
   double actual;
   if(!VolRealizada(desplaz, actual))
      return(false);
   int menores = 0;
   for(int k = 0; k < InpNPct; k++)
     {
      double v;
      if(!VolRealizada(desplaz + k, v)) return(false);
      if(v <= actual) menores++;
     }
   salida = (double)menores / InpNPct;
   return(true);
  }

bool MaxCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double pct, canal_alto, canal_bajo;
   bool hay_pct  = PercentilVol(1, pct);
   // Ambos canales INCLUYEN la barra que decide.
   bool hay_alto = MaxCierres(1, InpNCanal, canal_alto);
   int n_salida  = (int)MathMax(1, InpNCanal / 2);   // division entera, como el fuente
   bool hay_bajo = MinCierres(1, n_salida, canal_bajo);

   bool entrada = hay_alto && hay_pct
                  && cierre >= canal_alto
                  && pct < InpUmbralPct;

   bool salida = (hay_bajo && cierre <= canal_bajo)
                 || (hay_pct && pct > ESTRES_SALIDA);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
