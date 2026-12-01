//+------------------------------------------------------------------+
//| PAIR_eurusd-gbpusd_2h_8255b433.mq5                               |
//| Reversion del spread euro-dolar frente a libra-dolar, con dos    |
//| ventanas distintas y filtro de volatilidad expandida.            |
//|                                                                  |
//| LA MEDIA Y LA VOLATILIDAD USAN VENTANAS DISTINTAS                |
//|   146 para la media y 99 para la desviacion. El z mezcla las     |
//|   dos: `(spread - media_146) / vol_99`. Usar la misma para las   |
//|   dos —el error natural, porque asi lo hacen los otros cinco     |
//|   pares— cambia el z en todas las barras.                        |
//|                                                                  |
//| LA MEDIANA DE VOLATILIDAD ES EXPANDIDA, NO MOVIL                 |
//|   `vol.expanding(min_periods=ventana_vol).median()`: la mediana  |
//|   de TODAS las volatilidades vistas hasta ahora, no de una       |
//|   ventana. La historia solo crece, asi que el filtro de 2026     |
//|   depende de lo que paso en 2018.                                |
//|                                                                  |
//|   Por eso el EA reconstruye la historia completa en su primera   |
//|   barra: si arrancara tarde, la mediana seria otra para siempre  |
//|   y el port divergiria en toda la serie, no solo al principio.   |
//|                                                                  |
//| ddof=1, y el z se descarta si falta cualquiera de los tres.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentanaMedia = 146;                 // ventana_media
input int      InpVentanaVol   = 99;                  // ventana_vol
input double   InpZEntrada     = 1.7193603601656227;  // z_entrada
input double   InpZSalida      = 0.25855513694855226; // z_salida
input int      InpHoldMax      = 59;                  // hold_max
input string   InpSimboloB     = "GBPUSD_TESIS_2H";   // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

//--- Volatilidades vistas, SIEMPRE ordenadas: la historia solo crece.
double g_orden[];
int    g_n = 0;
bool   g_relleno = false;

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

//--- Media y desviacion de la ventana de `n` barras que TERMINA en `desp`.
bool MediaYDesv(const int desp, const int n, const int ddof,
                double &media, double &desv)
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
   desv = MathSqrt(sc / (n - ddof));
   return(true);
  }

void Insertar(const double v)
  {
   ArrayResize(g_orden, g_n + 1);
   int p = g_n;
   while(p > 0 && g_orden[p - 1] > v)
     { g_orden[p] = g_orden[p - 1]; p--; }
   g_orden[p] = v;
   g_n++;
  }

double Mediana(void)
  {
   int m = g_n / 2;
   return((g_n % 2 == 1) ? g_orden[m] : 0.5 * (g_orden[m - 1] + g_orden[m]));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_relleno)
     {
      //--- Toda la historia anterior de volatilidades, de una vez. Ver la
      //--- cabecera: sin esto la mediana seria otra durante TODA la serie.
      int total = Bars(_Symbol, _Period) - 1;
      for(int desp = total - InpVentanaVol + 1; desp >= 2; desp--)
        {
         double m0 = 0.0, d0 = 0.0;
         if(MediaYDesv(desp, InpVentanaVol, 1, m0, d0) && d0 > 0.0)
            Insertar(d0);
        }
      g_relleno = true;
     }

   double media = 0.0, vol = 0.0, s1 = 0.0;
   bool hay_media = MediaYDesv(1, InpVentanaMedia, 1, media, vol);
   double m_vol = 0.0, d_vol = 0.0;
   bool hay_vol = MediaYDesv(1, InpVentanaVol, 1, m_vol, d_vol) && d_vol > 0.0;
   if(!hay_vol || !Spread(1, s1))
      return;

   Insertar(d_vol);

   //--- Las DOS ventanas: media de 146, volatilidad de 99.
   if(!hay_media)
      return;
   double z = (s1 - media) / d_vol;

   if(g_n < InpVentanaVol)
      return;
   bool vol_ok = (d_vol > Mediana());

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(vol_ok && z < -InpZEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(vol_ok && z > InpZEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpZSalida || dentro >= InpHoldMax)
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
