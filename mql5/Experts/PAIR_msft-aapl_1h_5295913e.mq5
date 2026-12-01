//+------------------------------------------------------------------+
//| PAIR_msft-aapl_1h_5295913e.mq5                                   |
//| Reversion del spread msft-aapl por z-score con CONFIRMACION: la  |
//| entrada exige que la barra anterior ya estuviera lejos del nivel |
//| de confirmacion, ademas del cruce de la barra actual.             |
//|                                                                  |
//| LA CONFIRMACION USA EL z DE LA BARRA ANTERIOR                     |
//|   `z_prev = z.shift(1)`: la condicion de entrada compara z de la |
//|   barra actual Y z de la anterior contra                          |
//|   `umbral_entrada * confirmacion`. El port lee z en el            |
//|   desplazamiento 1 y en el 2 (una barra mas vieja), sin ningun   |
//|   buffer: las dos son ventanas rolling normales.                 |
//|                                                                  |
//| "not spread_caro" / "not spread_barato" SON REDUNDANTES PERO SE  |
//| REPLICAN IGUAL                                                    |
//|   Con un umbral positivo, z no puede ser a la vez menor que      |
//|   -umbral y mayor que umbral, asi que la negacion nunca cambia   |
//|   nada en la practica; se deja para ser fieles al fuente.         |
//|                                                                  |
//| UNA BARRA SIN z O SIN z_prev VALIDOS CUENTA PLAZO SI HAY POSICION |
//|   `if isnan(zi) or isnan(zpi): if en_largo: barras+=1; if        |
//|   en_corto: barras+=1; continue` -ni entra ni sale por z, solo   |
//|   podria cerrar por hold_max en la barra siguiente.               |
//|                                                                  |
//| SIN CONFLICTOS: la entrada solo se evalua estando plano y la     |
//| salida solo estando dentro. Los conf_* del catalogo dan 0.        |
//|                                                                  |
//| ddof=1, umbral de salida estricto (`<`).                          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana        = 123;                  // ventana
input double   InpUmbralEntrada  = 2.0702135371964436;   // umbral_entrada
input double   InpUmbralSalida   = 0.4611297010807166;   // umbral_salida
input double   InpConfirmacion   = 0.6715112135662407;   // confirmacion
input int      InpHoldMax        = 54;                   // hold_max
input string   InpSimboloB       = "AAPL_TESIS_1H";       // segunda pata
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde          = D'2018.01.01';
input datetime InpHasta          = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: en_largo / en_corto / barras_en_pos.
bool en_largo = false;
bool en_corto = false;
int  barras_en_pos = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Log-cociente de la barra `desp`. La pata B se lee por marca de tiempo.
bool Ratio(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca) - MathLog(cb);
   return(true);
  }

//--- Media y desviacion (ddof=1) de la ventana que TERMINA en `desp`.
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   double r[];
   ArrayResize(r, n);
   for(int k = 0; k < n; k++)
      if(!Ratio(desp + n - 1 - k, r[k]))
         return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += r[k];
   media = suma / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - media) * (r[k] - media);
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

bool ZEn(const int desp, double &z)
  {
   double media = 0.0, desv = 0.0, r1 = 0.0;
   if(!MediaYDesv(desp, InpVentana, media, desv) || desv <= 0.0 || !Ratio(desp, r1))
      return(false);
   z = (r1 - media) / desv;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double z = 0.0, z_prev = 0.0;
   bool hay_z     = ZEn(1, z);
   bool hay_zprev = ZEn(2, z_prev);

   if(!hay_z || !hay_zprev)
     {
      //--- Ver la cabecera: el plazo avanza si hay posicion, pero no se
      //--- evalua ni entrada ni salida por z esta barra.
      if(en_largo || en_corto)
         barras_en_pos++;
      return;
     }

   bool entrada_larga = false, entrada_corta = false, salida = false;
   double nivel_confirmacion = InpUmbralEntrada * InpConfirmacion;

   if(en_largo)
     {
      barras_en_pos++;
      if(MathAbs(z) < InpUmbralSalida || barras_en_pos >= InpHoldMax)
        { salida = true; en_largo = false; barras_en_pos = 0; }
     }
   else if(en_corto)
     {
      barras_en_pos++;
      if(MathAbs(z) < InpUmbralSalida || barras_en_pos >= InpHoldMax)
        { salida = true; en_corto = false; barras_en_pos = 0; }
     }
   else
     {
      bool spread_barato = (z < -InpUmbralEntrada) && (z_prev < -nivel_confirmacion);
      bool spread_caro   = (z > InpUmbralEntrada)  && (z_prev > nivel_confirmacion);

      if(spread_barato && !spread_caro)
        { entrada_larga = true; en_largo = true; barras_en_pos = 0; }
      else if(spread_caro && !spread_barato)
        { entrada_corta = true; en_corto = true; barras_en_pos = 0; }
     }

   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
