//+------------------------------------------------------------------+
//| PAIR_nzdusd-usdcad_2h_7ba9304c.mq5                               |
//| Reversion del spread nzdusd-usdcad por z-score. El dolar se      |
//| cancela SUMANDO los dos logaritmos, no restandolos.              |
//|                                                                  |
//| EL SPREAD ES log(A) + log(B)                                     |
//|   `s = log(nzdusd) + log(usdcad)`, que equivale a log(nzdcad):   |
//|   el usd esta abajo en el primero y arriba en el segundo. Todos  |
//|   los demas pares portados restan. Con una resta el spread seria |
//|   otra serie y el z no se parece ni de lejos.                    |
//|                                                                  |
//| LA MEDIANA DE SIGMA ES EXPANSIVA Y MIRA SOLO EL PASADO           |
//|   `sigma.shift(1).expanding(min_periods=194).median()`: la       |
//|   mediana de la barra i se calcula sobre TODAS las sigmas        |
//|   anteriores a i -no una ventana movil- y excluye la propia. Por |
//|   eso aqui se lee la mediana ANTES de meter la sigma de la barra |
//|   en el buffer. Y hacen falta 194 sigmas previas, asi que el     |
//|   filtro no existe hasta la barra 387; la primera entrada real   |
//|   cae justo ahi.                                                 |
//|                                                                  |
//|   El buffer se guarda ORDENADO por insercion binaria: con hasta  |
//|   25.000 sigmas, reordenarlo en cada barra costaria la corrida.  |
//|                                                                  |
//| EL BUFFER SE RECONSTRUYE DESDE LA HISTORIA                       |
//|   El tester adelanta el arranque y no dispara OnTick sobre las   |
//|   barras que deja atras; acumulando "al pasar" la mediana        |
//|   saldria de otro conjunto (es lo que le paso a `02520e69`). Si  |
//|   el buffer no termina en la barra anterior a la que se procesa, |
//|   se rehace desde InpDesde.                                      |
//|                                                                  |
//| UNA BARRA CON z NO FINITO NO CUENTA PLAZO                        |
//|   `if not np.isfinite(zi): continue` sale del bucle ANTES de     |
//|   tocar el contador. Al reves que `041c2087` y que `02520e69`,   |
//|   donde la barra invalida si corre el plazo.                     |
//|                                                                  |
//| SIN CONFLICTOS                                                   |
//|   El fuente no abre en la misma barra en que cerro               |
//|   (`salio_esta_barra`). Medido con run_pair_backtest sobre las   |
//|   25.615 barras intersecadas: el&sl, ec&sc, el&sc y ec&sl valen  |
//|   0, y el motor abre 180 veces para 180 entradas (97 largas + 83 |
//|   cortas). No hace falta guarda de conflicto.                    |
//|                                                                  |
//| ddof=1, y `vol_ok` es con igualdad: `sigma >= vol_floor*mediana`.|
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana   = 194;                 // ventana
input double   InpEntryZ    = 1.8546962912581781;  // entry_z
input double   InpExitZ     = 0.7358883677147793;  // exit_z
input double   InpVolFloor  = 0.8148475309909678;  // vol_floor
input int      InpHoldMax   = 51;                  // hold_max
input string   InpSimboloB  = "USDCAD_TESIS_2H";   // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

//--- Sigmas pasadas, SIEMPRE ordenadas de menor a mayor.
double   g_ord[];
int      g_ns = 0;

//--- Estado del fuente: posicion / barras_en_posicion.
int      g_pos    = 0;
int      g_barras = 0;
datetime g_ultima = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Log-spread SUMADO de la barra `desp`. Ver la cabecera.
bool Spread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca) + MathLog(cb);
   return(true);
  }

//--- Media y desviacion muestral (ddof=1) de la ventana que TERMINA en `desp`.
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

//--- Insercion binaria: el buffer queda ordenado y la mediana es un indice.
void EmpujarSigma(const double v)
  {
   ArrayResize(g_ord, g_ns + 1, 32768);
   int lo = 0, hi = g_ns;
   while(lo < hi)
     {
      int m = (lo + hi) / 2;
      if(g_ord[m] < v) lo = m + 1;
      else             hi = m;
     }
   for(int k = g_ns; k > lo; k--) g_ord[k] = g_ord[k - 1];
   g_ord[lo] = v;
   g_ns++;
  }

double MedianaSigma(void)
  {
   int m = g_ns / 2;
   return((g_ns % 2 == 1) ? g_ord[m] : 0.5 * (g_ord[m - 1] + g_ord[m]));
  }

//--- Un paso del bucle del fuente sobre la barra `desp`.
void Paso(const int desp, bool &entrada_larga, bool &entrada_corta, bool &salida)
  {
   entrada_larga = false;
   entrada_corta = false;
   salida        = false;

   double media = 0.0, sigma = 0.0;
   bool hay_sigma = MediaYDesv(desp, InpVentana, media, sigma);

   //--- shift(1): la mediana se lee ANTES de meter la sigma de esta barra.
   bool hay_mediana = (g_ns >= InpVentana);
   double piso = 0.0;
   if(hay_mediana)
      piso = InpVolFloor * MedianaSigma();
   if(hay_sigma)
      EmpujarSigma(sigma);

   double s = 0.0;
   if(!hay_sigma || sigma <= 0.0 || !Spread(desp, s))
      return;                              // z no finito: ni contador ni nada

   double z = (s - media) / sigma;
   bool vol_ok = hay_mediana && (sigma >= piso);

   bool salio = false;
   if(g_pos != 0)
     {
      g_barras++;
      if(MathAbs(z) < InpExitZ || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_pos    = 0;
         g_barras = 0;
         salio    = true;
        }
     }

   //--- No se abre en la misma barra en que se cerro.
   if(g_pos != 0 || salio || !vol_ok)
      return;

   if(z < -InpEntryZ)
     {
      entrada_larga = true;
      g_pos         = 1;
      g_barras      = 0;
     }
   else
      if(z > InpEntryZ)
        {
         entrada_corta = true;
         g_pos         = -1;
         g_barras      = 0;
        }
  }

//--- Rehace el buffer de sigmas y la maquina desde la barra mas vieja
//--- posterior a InpDesde hasta la 2. Ver la cabecera.
void Reconstruir(void)
  {
   ArrayResize(g_ord, 0, 32768);
   g_ns     = 0;
   g_pos    = 0;
   g_barras = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;

   for(int d = viejo; d >= 2; d--)
     {
      bool el = false, ec = false, sa = false;
      Paso(d, el, ec, sa);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- El buffer tiene que terminar en la barra inmediatamente anterior.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada_larga = false, entrada_corta = false, salida = false;
   Paso(1, entrada_larga, entrada_corta, salida);

   //--- `salio_esta_barra` del fuente excluye salida y entrada en la misma
   //--- barra: 0 conflictos medidos. No hay guarda que poner.
   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
