//+------------------------------------------------------------------+
//| PAIR_usdchf-usdjpy_4h_b72e0f83.mq5                               |
//| Reversion del log-spread USDCHF/USDJPY con filtro de deriva.     |
//|                                                                  |
//| EL FILTRO `plano` NUNCA ES NaN, Y ESO IMPORTA                    |
//|   El fuente escribe `(pendiente_norm < tol).astype(float)`. En    |
//|   pandas `NaN < tol` es False, y `astype(float)` lo vuelve 0,0:   |
//|   `plano` sale 0 o 1 y JAMAS NaN.                                 |
//|                                                                  |
//|   Por eso la guarda `if np.isnan(plano_t): continue` del fuente   |
//|   no se dispara nunca, y solo el z decide si la barra se salta.   |
//|   Un port que tratara la pendiente indefinida como "barra        |
//|   invalida" saltaría barras que el motor SI proceso, y perdería   |
//|   las salidas por plazo de esas barras.                           |
//|                                                                  |
//|   Aqui se replica tal cual: pendiente indefinida = plano 0 = no   |
//|   entra, pero la barra se procesa igual.                          |
//|                                                                  |
//| LA PENDIENTE NECESITA LA MEDIA DE DOS SITIOS                     |
//|   `media.diff(V//2)` compara la media de la barra 1 con la de     |
//|   V//2 barras antes. Hacen falta DOS ventanas de media, no una,   |
//|   y la de atras tiene que existir entera.                         |
//|                                                                  |
//| LAS SALIDAS SON ASIMETRICAS                                      |
//|   El largo sale con `z >= -z_salida` y el corto con               |
//|   `z <= z_salida`. NO es `abs(z) < z_salida` como en los otros    |
//|   pares: un largo tambien sale si el z se dispara al alza.        |
//|   Escribir el valor absoluto aqui perdería esas salidas.          |
//|                                                                  |
//| ddof=1 y SIN shift: la ventana incluye la barra que decide.      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana       = 75;                  // ventana
input double   InpUmbralZ       = 2.1071178402018247;  // umbral_z
input double   InpZSalida       = 0.6075748340526151;  // z_salida
input int      InpHoldMax       = 55;                  // hold_max
input double   InpTolPendiente  = 1.1781124883044432;  // tol_pendiente
input string   InpSimboloB      = "USDJPY_TESIS_4H";
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Log-spread de la barra `desp`.                                   |
//+------------------------------------------------------------------+
bool Spread(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0)
      return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb))
      return(false);
   salida = MathLog(ca) - MathLog(cb);
   return(true);
  }

//+------------------------------------------------------------------+
//| Media y desviacion (ddof=1) de la ventana que termina en `base`. |
//+------------------------------------------------------------------+
bool MediaYSigma(const int base, double &media, double &sigma)
  {
   double s[];
   ArrayResize(s, InpVentana);
   for(int k = 0; k < InpVentana; k++)
      if(!Spread(base + InpVentana - 1 - k, s[k]))
         return(false);

   double suma = 0.0;
   for(int k = 0; k < InpVentana; k++)
      suma += s[k];
   media = suma / InpVentana;

   double sc = 0.0;
   for(int k = 0; k < InpVentana; k++)
      sc += (s[k] - media) * (s[k] - media);
   sigma = MathSqrt(sc / (InpVentana - 1));      // ddof=1
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double media = 0.0, sigma = 0.0, spread = 0.0;
   if(!MediaYSigma(1, media, sigma) || sigma <= 0.0)
      return;                                   // z NaN: la barra se salta
   if(!Spread(1, spread))
      return;

   double z = (spread - media) / sigma;

   //--- Pendiente normalizada. Si la media de atras no existe, `plano` es 0
   //--- —no es "barra invalida"—: ver la cabecera.
   int medio = (int)MathMax(InpVentana / 2, 1);
   double media_atras = 0.0, sigma_atras = 0.0;
   double plano = 0.0;
   if(MediaYSigma(1 + medio, media_atras, sigma_atras))
     {
      double pendiente_norm = MathAbs(media - media_atras) / sigma;
      if(pendiente_norm < InpTolPendiente)
         plano = 1.0;
     }

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      bool es_plano = (plano >= 0.5);
      if(es_plano && z < -InpUmbralZ)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(es_plano && z > InpUmbralZ)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      bool salir = false;
      //--- Asimetricas a proposito. NO es abs(z) < z_salida.
      if(posicion == 1 && z >= -InpZSalida)       salir = true;
      else if(posicion == -1 && z <= InpZSalida)  salir = true;
      else if(dentro >= InpHoldMax)               salir = true;
      if(salir)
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
