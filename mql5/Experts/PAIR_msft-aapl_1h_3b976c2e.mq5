//+------------------------------------------------------------------+
//| PAIR_msft-aapl_1h_3b976c2e.mq5                                   |
//| Reversion del spread msft-aapl por z-score de un RESIDUO: el     |
//| log-cociente menos su propia media movil, normalizado por la     |
//| desviacion del residuo (no la del log-cociente).                 |
//|                                                                  |
//| EL RESIDUO Y SU DESVIACION USAN VENTANAS DISTINTAS                |
//|   `log_spread - media_movil(ma_window)` da el residuo; su        |
//|   desviacion es `residual.rolling(vol_window).std()`. Las dos    |
//|   ventanas (ma_window, vol_window) son parametros independientes |
//|   y no coinciden en valor.                                        |
//|                                                                  |
//| LA DESVIACION DEL RESIDUO INCLUYE EL RESIDUO ACTUAL, SIN SHIFT   |
//|   El buffer de residuos (FIFO de hasta vol_window, solo validos; |
//|   min_periods = vol_window, todo o nada) se empuja ANTES de leer |
//|   su propia desviacion.                                          |
//|                                                                  |
//| z = inf SE TRATA COMO INVALIDO                                    |
//|   `z.replace([inf,-inf], np.nan)`: si la desviacion del residuo  |
//|   es 0 el z seria infinito: se exige desviacion > 0.              |
//|                                                                  |
//| UNA BARRA INVALIDA CUENTA PLAZO PERO NO SALE POR z                 |
//|   `if isnan(zi): if position != 0: bars_in_position += 1;        |
//|   continue`.                                                      |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                  |
//|                                                                  |
//| ddof=1, umbrales estrictos.                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpMaWindow  = 49;                   // ma_window
input int      InpVolWindow = 99;                   // vol_window
input double   InpEntryZ    = 1.05263237124298;     // entry_z
input double   InpExitZ     = 0.19773502458209166;  // exit_z
input int      InpHoldMax   = 59;                   // hold_max
input string   InpSimboloB  = "AAPL_TESIS_1H";       // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

//--- FIFO de residuos validos, hasta InpVolWindow entradas.
double   g_res[];
int      g_nr     = 0;
datetime g_ultima = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- log(a/b) de la barra `desp`. La pata B se lee por marca de tiempo.
bool LogSpread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca / cb);
   return(true);
  }

//--- Media (sin ddof) del log-spread en la ventana de `n` barras que
//--- TERMINA en `desp`.
bool MediaLogSpread(const int desp, const int n, double &media)
  {
   double suma = 0.0;
   for(int k = 0; k < n; k++)
     {
      double v = 0.0;
      if(!LogSpread(desp + k, v))
         return(false);
      suma += v;
     }
   media = suma / n;
   return(true);
  }

//--- Residuo de la barra `desp`: log-spread menos su media movil de
//--- InpMaWindow barras que TERMINA en esa misma barra.
bool ResiduoEn(const int desp, double &residuo)
  {
   double ls = 0.0, ma = 0.0;
   if(!LogSpread(desp, ls) || !MediaLogSpread(desp, InpMaWindow, ma))
      return(false);
   residuo = ls - ma;
   return(true);
  }

void EmpujarResiduo(const double v)
  {
   if(g_nr < InpVolWindow)
     {
      ArrayResize(g_res, g_nr + 1);
      g_res[g_nr] = v; g_nr++;
      return;
     }
   for(int k = 1; k < g_nr; k++) g_res[k - 1] = g_res[k];
   g_res[g_nr - 1] = v;
  }

//--- Desviacion (ddof=1) del buffer de residuos.
double DesvResiduo(void)
  {
   double suma = 0.0;
   for(int k = 0; k < g_nr; k++) suma += g_res[k];
   double media = suma / g_nr;
   double sc = 0.0;
   for(int k = 0; k < g_nr; k++) sc += (g_res[k] - media) * (g_res[k] - media);
   return(MathSqrt(sc / (g_nr - 1)));
  }

//--- Un paso del fuente sobre la barra `desp`. Si `aplicar`, empuja el
//--- residuo al buffer ANTES de leer su propia desviacion.
bool PasoIndicadores(const int desp, const bool aplicar, double &z)
  {
   double residuo = 0.0;
   bool hay_res = ResiduoEn(desp, residuo);
   if(aplicar && hay_res)
      EmpujarResiduo(residuo);

   if(!hay_res || g_nr < InpVolWindow)
      return(false);

   double desv = DesvResiduo();
   if(desv <= 0.0)
      return(false);

   z = residuo / desv;
   return(true);
  }

//--- Rehace el buffer de residuos desde la historia.
void Reconstruir(void)
  {
   ArrayResize(g_res, 0);
   g_nr = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;

   for(int d = viejo; d >= 2; d--)
     {
      double z = 0.0;
      PasoIndicadores(d, true, z);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   double z = 0.0;
   bool hay_z = PasoIndicadores(1, true, z);

   if(!hay_z)
     {
      //--- Ver la cabecera: el plazo avanza, pero no hay cruce de z que evaluar.
      if(posicion != 0)
         dentro++;
      return;
     }

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z < -InpEntryZ)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpEntryZ)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpExitZ || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
