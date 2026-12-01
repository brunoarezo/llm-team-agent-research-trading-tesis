//+------------------------------------------------------------------+
//| MOME_xauusd_4h_6fbc449d.mq5                                      |
//| Momentum de lookback barras en el oro filtrado por calidad del   |
//| recorrido (retorno dividido por su propia volatilidad) y por     |
//| ruptura del maximo reciente; suelta cuando el momentum se apaga, |
//| cuando el cierre pierde su media o al agotarse el plazo.         |
//|                                                                  |
//| EL FUENTE ES UNA MAQUINA DE ESTADOS, NO DOS MASCARAS CRUDAS      |
//|   El bucle de generate_signals solo mira raw_entry cuando esta   |
//|   plano y solo mira las tres salidas cuando esta dentro, con un  |
//|   else: por eso nunca hay entrada y salida en la misma barra (0  |
//|   conflictos en el .md). El port lleva las MISMAS variables      |
//|   (g_dentro, g_barras) en vez de consultar al arnes, para que    |
//|   las senales sean las de Python aunque el arnes se haya         |
//|   quedado sin poder ejecutar alguna.                             |
//|                                                                  |
//| EL PLAZO SE CUENTA DESDE LA BARRA SIGUIENTE A LA ENTRADA         |
//|   bars_in_trade se pone a 0 en la barra de entrada y se          |
//|   incrementa ANTES de comprobar, asi que vale 1 en la barra      |
//|   siguiente: la salida por tiempo cae hold_max barras despues.   |
//|                                                                  |
//| CALIDAD CON VOLATILIDAD CERO                                     |
//|   ret_n / (0 * sqrt(lookback)) es +inf en pandas si ret_n > 0 y  |
//|   NaN si ret_n es 0. Como la entrada ya exige ret_n > 0, con     |
//|   volatilidad nula el filtro de calidad se da por cumplido.      |
//|                                                                  |
//| EL MAXIMO PREVIO EXCLUYE LA BARRA QUE DECIDE                     |
//|   close.shift(1).rolling(lookback-1).max() son los cierres de    |
//|   las barras 1 a lookback-1 anteriores: lookback-1 valores que   |
//|   empiezan en el desplazamiento desp+1.                          |
//|                                                                  |
//| CALENTAMIENTO: el tester adelanta el arranque ~100 barras y no   |
//|   dispara OnTick sobre ellas. Con lookback 14 Python ya puede    |
//|   entrar en la barra 14, asi que la maquina de estados podria    |
//|   llegar al arranque estando DENTRO. Calentar() repasa la        |
//|   historia previa (acotada a InpDesde) sin operar para dejar     |
//|   g_dentro y g_barras como los tendria Python.                   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpLookback = 14;                  // lookback
input double   InpQMin     = 0.37202591477633273; // q_min
input int      InpExitMa   = 19;                  // exit_ma
input int      InpHoldMax  = 43;                  // hold_max
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

bool g_dentro   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   if(n <= 0) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Maximo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   if(n <= 0) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- close / close.shift(lookback) - 1 en la barra `desp`.
bool RetornoN(const int desp, double &salida)
  {
   double a = iClose(_Symbol, _Period, desp);
   double b = iClose(_Symbol, _Period, desp + InpLookback);
   if(a <= 0.0 || b <= 0.0) return(false);
   salida = a / b - 1.0;
   return(true);
  }

//--- Desviacion muestral (ddof=1) de los `n` ultimos retornos logaritmicos.
bool VolLog(const int desp, const int n, double &salida)
  {
   if(n < 2) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n + 1, c) != n + 1) return(false);
   double lr[];
   ArrayResize(lr, n);
   for(int k = 0; k < n; k++)
     {
      if(c[k] <= 0.0 || c[k + 1] <= 0.0) return(false);
      lr[k] = MathLog(c[k + 1] / c[k]);
     }
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += lr[k];
   double media = suma / n;
   double acum = 0.0;
   for(int k = 0; k < n; k++) acum += (lr[k] - media) * (lr[k] - media);
   salida = MathSqrt(acum / (n - 1));
   return(true);
  }

//+------------------------------------------------------------------+
//| Avanza la maquina de estados con la barra cerrada `desp` y       |
//| devuelve las senales de esa barra. Misma funcion para el         |
//| calentamiento y para OnTick.                                     |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);

   double ret = 0.0;
   bool hay_ret = RetornoN(desp, ret);

   if(!g_dentro)
     {
      double vol = 0.0, pmax = 0.0;
      bool hay_vol  = VolLog(desp, InpLookback, vol);
      bool hay_pmax = MaxCierres(desp + 1, InpLookback - 1, pmax);

      bool ok = hay_ret && hay_vol && hay_pmax && (ret > 0.0) && (cierre > pmax);
      if(ok)
        {
         //--- calidad = ret_n / (vol_n * sqrt(lookback)); vol 0 -> +inf.
         if(vol > 0.0)
            ok = (ret / (vol * MathSqrt((double)InpLookback))) > InpQMin;
         else
            ok = (ret > 0.0);
        }
      if(ok)
        {
         entrada  = true;
         g_dentro = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      double ma = 0.0;
      bool hay_ma = MediaCierres(desp, InpExitMa, ma);

      bool ret_ok  = hay_ret && (ret <= 0.0);
      bool ma_ok   = hay_ma  && (cierre < ma);
      bool time_ok = (g_barras >= InpHoldMax);
      if(ret_ok || ma_ok || time_ok)
        {
         salida   = true;
         g_dentro = false;
         g_barras = 0;
        }
     }
   return(true);
  }

//--- Barras cerradas anteriores a la barra 1, de la mas vieja a la mas
//--- nueva y acotadas a InpDesde: solo forman el estado, no operan.
void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
     }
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

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
