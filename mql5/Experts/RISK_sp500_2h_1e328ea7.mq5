//+------------------------------------------------------------------+
//| RISK_sp500_2h_1e328ea7.mq5                                       |
//| Compra del S&P 500 2h cuando la volatilidad realizada corta se   |
//| dispara frente a la larga tras una caida, dentro de un regimen   |
//| alcista; suelta cuando el cociente se normaliza o a las 24       |
//| barras.                                                          |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| PRIMER PORT DE LA FAMILIA RISK                                   |
//|   Estructura de VOLA_sp500_2h_26babda9 (desviacion muestral de   |
//|   log-retornos que TERMINAN en la barra que decide) y maquina de |
//|   estados con Calentar() de INTR_xauusd_1h_d2013799.             |
//|                                                                  |
//| LOS INDICADORES                                                  |
//|   `log_ret = log(close / close.shift(1))`; rv_corta y rv_larga   |
//|   son `rolling(n).std()` (ddof = 1) sin shift; `ratio` es su     |
//|   cociente. `ret_acum_fast` es la SUMA de los rv_fast log-       |
//|   retornos, no log(c / c[-rv_fast]). La tendencia es la media    |
//|   simple de trend_len cierres, comparada con `close >=`.         |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES LA DEL FUENTE Y COINCIDE CON EL MOTOR   |
//|   El fuente solo emite entrada estando plano y salida estando    |
//|   dentro (1.026 entradas crudas, 130 emitidas = 130 operaciones).|
//|   Dentro, cuenta barras desde la siguiente a la de entrada y     |
//|   sale con `ratio <= ratio_out` (un ratio NaN no sale) o con     |
//|   `bars_in_trade >= HOLD_MAX`. En la barra de salida no mira la  |
//|   entrada. Medido: 76 de 130 salen por tiempo.                   |
//|   El estado arranca en la primera barra de la serie: Calentar()  |
//|   lo repasa sobre la historia anterior al arranque desplazado    |
//|   del tester, acotada a InpDesde.                                |
//|                                                                  |
//| HOLD_MAX = 24 ES FIJO, NO ES PARAMETRO                           |
//|   Constante del fuente, fuera de PARAM_SPACE: #define.           |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES. La guarda queda.    |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpRvFast   = 12;                   // rv_fast
input int      InpRvSlow   = 95;                   // rv_slow
input double   InpRatioIn  = 1.461501427611626;    // ratio_in
input double   InpRatioOut = 0.7360353061974466;   // ratio_out
input int      InpTrendLen = 498;                  // trend_len
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define HOLD_MAX 24

CTesisArnes arnes;

bool g_dentro   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Desviacion muestral y suma de los `n` log-retornos que TERMINAN  |
//| en `desp`. Hacen falta n + 1 cierres.                             |
//+------------------------------------------------------------------+
bool VolLog(const int desp, const int n, double &desv, double &suma)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n + 1, c) != n + 1)
      return(false);
   double r[];
   ArrayResize(r, n);
   suma = 0.0;
   for(int i = 0; i < n; i++)
     {
      if(c[i] <= 0.0 || c[i + 1] <= 0.0) return(false);
      r[i] = MathLog(c[i + 1] / c[i]);
      suma += r[i];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int i = 0; i < n; i++)
      acum += (r[i] - media) * (r[i] - media);
   desv = MathSqrt(acum / (n - 1));
   return(true);
  }

//--- Cociente de volatilidades. Falso donde pandas daria NaN.
bool Ratio(const int desp, double &ratio, double &suma_corta)
  {
   double corta = 0.0, larga = 0.0, suma_larga = 0.0;
   if(!VolLog(desp, InpRvFast, corta, suma_corta)) return(false);
   if(!VolLog(desp, InpRvSlow, larga, suma_larga)) return(false);
   if(larga <= 0.0) return(false);
   ratio = corta / larga;
   return(true);
  }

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
//| Un paso de la maquina de estados del fuente sobre la barra desp. |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   double ratio = 0.0, acum = 0.0;
   bool hay_ratio = Ratio(desp, ratio, acum);

   if(!g_dentro)
     {
      double sma = 0.0;
      bool hay_sma = MediaCierres(desp, InpTrendLen, sma);
      if(hay_ratio && hay_sma && ratio >= InpRatioIn && acum < 0.0 && c1 >= sma)
        {
         entrada  = true;
         g_dentro = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      bool por_ratio  = hay_ratio && (ratio <= InpRatioOut);
      bool por_tiempo = (g_barras >= HOLD_MAX);
      if(por_ratio || por_tiempo)
        {
         salida   = true;
         g_dentro = false;
         g_barras = 0;
        }
     }
   return(true);
  }

//--- Barras cerradas de [InpDesde, barra 1), de la mas vieja a la mas
//--- nueva, sin operar.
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
   Print("RISK_1e328ea7: calentamiento sobre ", repasadas, " barras previas");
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
