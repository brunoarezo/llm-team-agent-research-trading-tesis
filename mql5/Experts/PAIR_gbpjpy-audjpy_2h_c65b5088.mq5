//+------------------------------------------------------------------+
//| PAIR_gbpjpy-audjpy_2h_c65b5088.mq5                               |
//| Reversion del spread GBPJPY/AUDJPY con confirmacion en la barra   |
//| anterior.                                                         |
//|                                                                   |
//| LA NORMALIZACION DEL FUENTE ES UN DESPLAZAMIENTO CONSTANTE        |
//|   El fuente resta el log de la PRIMERA barra a cada pata:         |
//|                                                                   |
//|       spread = (log_a - log_a[0]) - (log_b - log_b[0])            |
//|                                                                   |
//|   Eso es `log_a - log_b` menos una constante, y el z es invariante |
//|   a sumarle una constante al spread: se cancela contra su propia   |
//|   media. Comprobado transliterando las dos formas sobre las 25.615 |
//|   barras — las cuatro series salen identicas.                      |
//|                                                                   |
//|   Por eso este EA NO necesita conocer la primera barra de la serie, |
//|   que en el tester no siempre esta disponible. Intentar replicarlo  |
//|   literalmente habria atado el port al arranque del tester, que es  |
//|   justo lo que cambia entre la etapa 1 y la 2.                      |
//|                                                                   |
//| ddof=0 Y SIN shift                                                 |
//|   `std(ddof=0)` divide por V. Y no hay .shift(1): la ventana       |
//|   INCLUYE la barra que decide, [i-V+1, i]. El par eurjpy-gbpjpy    |
//|   usa ddof=1 y este no; son decisiones distintas de dos            |
//|   estrategias distintas y no se pueden unificar.                    |
//|                                                                   |
//| EL NaN NO TOCA EL CONTADOR                                         |
//|   Si el z o el z de la barra anterior son NaN, el fuente hace      |
//|   `continue` SIN incrementar `barras_en_pos`. Es lo contrario de   |
//|   lo que hace eurjpy-gbpjpy, que si lo incrementa. Copiar el del   |
//|   otro par correría el plazo de mas y sacaría antes de tiempo.     |
//|                                                                   |
//| LA CONFIRMACION MIRA DOS BARRAS                                    |
//|   Entra si el z de la barra 1 pasa el umbral Y el de la barra 2    |
//|   ya iba en esa direccion con medio umbral. Hacen falta las DOS    |
//|   ventanas, no una.                                                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana       = 83;                  // ventana del z
input double   InpUmbralZ       = 2.4527279442352845;  // umbral_z
input double   InpUmbralZSalida = 0.681048048231082;   // umbral_z_salida
input int      InpHoldMax       = 87;                  // hold_max
input string   InpSimboloB      = "AUDJPY_TESIS_2H";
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
//| z de la barra `base`, con la ventana que la incluye, ddof=0.     |
//+------------------------------------------------------------------+
bool ZEn(const int base, double &z)
  {
   double s[];
   ArrayResize(s, InpVentana);
   for(int k = 0; k < InpVentana; k++)
     {
      int desp = base + InpVentana - 1 - k;   // k=V-1 -> la barra `base`
      double ca = iClose(_Symbol, _Period, desp);
      if(ca <= 0.0)
         return(false);
      double cb = 0.0;
      if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb))
         return(false);
      s[k] = MathLog(ca) - MathLog(cb);
     }

   double suma = 0.0;
   for(int k = 0; k < InpVentana; k++)
      suma += s[k];
   double media = suma / InpVentana;

   double sc = 0.0;
   for(int k = 0; k < InpVentana; k++)
      sc += (s[k] - media) * (s[k] - media);
   double desv = MathSqrt(sc / InpVentana);      // ddof=0: divide por V
   if(desv <= 0.0)
      return(false);

   z = (s[InpVentana - 1] - media) / desv;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double z = 0.0, z_prev = 0.0;
   //--- Sin las dos, `continue` LIMPIO: el contador no se toca.
   if(!ZEn(1, z) || !ZEn(2, z_prev))
      return;

   double confirmacion = InpUmbralZ * 0.5;
   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      bool barato = (z < -InpUmbralZ) && (z_prev < -confirmacion);
      bool caro   = (z >  InpUmbralZ) && (z_prev >  confirmacion);
      if(barato && !caro)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(caro && !barato) { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpUmbralZSalida || dentro >= InpHoldMax)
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
