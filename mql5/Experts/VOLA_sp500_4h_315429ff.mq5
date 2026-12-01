//+------------------------------------------------------------------+
//| VOLA_sp500_4h_315429ff.mq5                                       |
//| Port de "Prima de volatilidad realizada en el S&P 500"           |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA DESVIACION ES MUESTRAL, NO POBLACIONAL                         |
//|   `Series.rolling(n).std()` de pandas divide por n-1. Dividir por |
//|   n da un valor sistematicamente menor y mueve el percentil de    |
//|   todas las barras.                                               |
//|                                                                  |
//| EL PERCENTIL CUENTA ESTRICTAMENTE MENORES                         |
//|   `(x < x[-1]).sum() / len(x)`: la propia barra no se cuenta a si |
//|   misma, y los empates tampoco. Con `<=` el rango sube y el       |
//|   umbral de entrada deja de dispararse donde deberia.             |
//|                                                                  |
//| MAQUINA DE ESTADOS CON TOPE DE BARRAS                             |
//|   La salida por `max_hold` cuenta barras DENTRO de la posicion,   |
//|   empezando en 1 en la barra siguiente a la entrada.              |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpRvWindow   = 16;                    // ventana de la volatilidad
input int      InpRankWindow = 590;                   // ventana del percentil
input double   InpPctThresh  = 0.20837971554719464;   // percentil de entrada
input double   InpExitPct    = 0.654709001750238;     // percentil de salida
input int      InpMaxHold    = 20;                    // tope de barras en posicion
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

// Estado, igual que el bucle del fuente.
bool en_posicion = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Volatilidad realizada: desviacion MUESTRAL de los log-retornos de |
//| las `InpRvWindow` barras que terminan en `desplaz`.               |
//+------------------------------------------------------------------+
bool VolRealizada(const int desplaz, double &salida)
  {
   int n = InpRvWindow;
   // Un cierre extra: el primer log-retorno necesita su cierre anterior.
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, n + 1, c) != n + 1)
      return(false);

   double r[];
   ArrayResize(r, n);
   double suma = 0.0;
   for(int i = 0; i < n; i++)
     {
      if(c[i] <= 0.0 || c[i + 1] <= 0.0)
         return(false);
      r[i] = MathLog(c[i + 1] / c[i]);
      suma += r[i];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int i = 0; i < n; i++)
      acum += (r[i] - media) * (r[i] - media);
   salida = MathSqrt(acum / (n - 1));   // ddof=1, como pandas
   return(true);
  }

//+------------------------------------------------------------------+
//| Percentil de la volatilidad de la barra `desplaz` dentro de las   |
//| `InpRankWindow` volatilidades que terminan en ella.               |
//+------------------------------------------------------------------+
bool PercentilVol(const int desplaz, double &salida)
  {
   double actual;
   if(!VolRealizada(desplaz, actual))
      return(false);

   int menores = 0;
   for(int k = 0; k < InpRankWindow; k++)
     {
      double v;
      if(!VolRealizada(desplaz + k, v))
         return(false);
      if(v < actual)
         menores++;
     }
   salida = (double)menores / InpRankWindow;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double rango, rv, rv_previa;
   bool hay_rango = PercentilVol(1, rango);
   bool hay_rv    = VolRealizada(1, rv);
   bool hay_prev  = VolRealizada(1 + InpRvWindow, rv_previa);   // rv.shift(rv_window)

   bool entrada = false;
   bool salida  = false;

   if(en_posicion)
     {
      barras_dentro++;
      if((hay_rango && rango > InpExitPct) || barras_dentro >= InpMaxHold)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
        }
     }
   else
      if(hay_rango && hay_rv && hay_prev
         && rango < InpPctThresh && rv < rv_previa)
        {
         entrada = true;
         en_posicion = true;
         barras_dentro = 0;
        }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
