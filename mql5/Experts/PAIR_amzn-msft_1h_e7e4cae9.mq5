//+------------------------------------------------------------------+
//| PAIR_amzn-msft_1h_e7e4cae9.mq5                                   |
//| Reversion del spread amzn-msft por z-score, con stop por z       |
//| extremo y filtro de dispersion relativa: la propia desviacion no |
//| puede ser demasiado chica frente a su media movil.                |
//|                                                                  |
//| LA DESVIACION TIENE SU PROPIA MEDIA MOVIL, SIN SHIFT               |
//|   `desv_media_rel = desv / desv.rolling(ventana).mean()`: la     |
//|   media de esa segunda ventana INCLUYE la desviacion de la barra |
//|   actual (no hay shift). El buffer de desviaciones se empuja     |
//|   ANTES de leer su propio promedio, igual que la mediana de      |
//|   `74e6b49d`. min_periods es igual a la ventana (todo o nada),   |
//|   asi que un FIFO que solo guarde valores validos basta: la      |
//|   desviacion no vuelve a ser NaN una vez superado el             |
//|   calentamiento.                                                  |
//|                                                                  |
//| LA SALIDA TIENE DOS GATILLOS DE z, NO UNO                        |
//|   Sale por reversion (`abs(z) < z_salida`) O por estar demasiado |
//|   extendida (`abs(z) > z_stop`), ademas del hold_max.             |
//|                                                                  |
//| UNA BARRA INVALIDA (z O DISPERSION) CUENTA PLAZO PERO NO EVALUA  |
//|   `if isnan(zi) or not vi: if posicion != 0: barras += 1;        |
//|   continue`: ni entra ni sale por z/stop esa barra, solo el      |
//|   hold_max puede cerrarla.                                        |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                  |
//|                                                                  |
//| ddof=1, umbrales estrictos.                                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana   = 192;                  // ventana
input double   InpZEntrada  = 1.450006378463783;    // z_entrada
input double   InpZSalida   = 0.9366481935250703;   // z_salida
input double   InpZStop     = 4.0420976622470945;   // z_stop
input int      InpHoldMax   = 35;                   // hold_max
input string   InpSimboloB  = "MSFT_TESIS_1H";       // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

//--- FIFO de desviaciones validas, hasta InpVentana entradas.
double   g_desv[];
int      g_nd     = 0;
datetime g_ultima = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Log-spread de la barra `desp`. La pata B se lee por marca de tiempo.
bool Spread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca) - MathLog(cb);
   return(true);
  }

//--- Media y desviacion (ddof=1) de la ventana de `n` barras que TERMINA en `desp`.
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   double s[];
   ArrayResize(s, n);
   for(int k = 0; k < n; k++)
      if(!Spread(desp + n - 1 - k, s[k]))
         return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += s[k];
   media = suma / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (s[k] - media) * (s[k] - media);
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

void EmpujarDesv(const double v)
  {
   if(g_nd < InpVentana)
     {
      ArrayResize(g_desv, g_nd + 1);
      g_desv[g_nd] = v; g_nd++;
      return;
     }
   for(int k = 1; k < g_nd; k++) g_desv[k - 1] = g_desv[k];
   g_desv[g_nd - 1] = v;
  }

double MediaDesv(void)
  {
   double suma = 0.0;
   for(int k = 0; k < g_nd; k++) suma += g_desv[k];
   return(suma / g_nd);
  }

//--- Un paso del fuente sobre la barra `desp`. Si `aplicar`, empuja la
//--- desviacion al buffer ANTES de leer su propio promedio (ver cabecera).
bool PasoIndicadores(const int desp, const bool aplicar, double &z, bool &desv_valida)
  {
   double media = 0.0, desv = 0.0, s1 = 0.0;
   bool hay = MediaYDesv(desp, InpVentana, media, desv) && desv > 0.0
              && Spread(desp, s1);
   if(aplicar && hay)
      EmpujarDesv(desv);

   desv_valida = false;
   if(!hay)
      return(false);
   z = (s1 - media) / desv;
   if(g_nd >= InpVentana)
     {
      double media_desv = MediaDesv();
      double rel = desv / media_desv;
      desv_valida = (rel > 0.25);
     }
   return(true);
  }

//--- Rehace el buffer de desviaciones desde la historia.
void Reconstruir(void)
  {
   ArrayResize(g_desv, 0);
   g_nd = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;

   for(int d = viejo; d >= 2; d--)
     {
      double z = 0.0; bool dv = false;
      PasoIndicadores(d, true, z, dv);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   double z = 0.0; bool desv_valida = false;
   bool hay = PasoIndicadores(1, true, z, desv_valida);

   if(!hay || !desv_valida)
     {
      //--- Ver la cabecera: el plazo avanza, pero no se evalua z ni stop.
      if(posicion != 0)
         dentro++;
      return;
     }

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z < -InpZEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpZEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpZSalida || MathAbs(z) > InpZStop || dentro >= InpHoldMax)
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
