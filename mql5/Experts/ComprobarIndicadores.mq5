//+------------------------------------------------------------------+
//| ComprobarIndicadores.mq5                                         |
//| Smoke test de TesisIndicadores.mqh: que compile y que las ocho   |
//| funciones sean llamables con las firmas que el port espera.      |
//|                                                                  |
//| Nadie mas incluye el .mqh de indicadores hasta que existe el     |
//| primer port, asi que sin este archivo un error de sintaxis ahi   |
//| no aparece hasta mucho despues.                                  |
//|                                                                  |
//| No comprueba los VALORES: eso se verifica en Python contra la    |
//| expresion exacta de pandas, en                                   |
//| tests/mt5/test_indicadores_referencia.py.                        |
//+------------------------------------------------------------------+
#property strict

#include <TesisIndicadores.mqh>

int OnInit()
  {
   double cierres[] = {10, 11, 12, 11, 13, 12, 14, 15, 14, 16};
   double altos[]   = {11, 12, 13, 12, 14, 13, 15, 16, 15, 17};
   double bajos[]   = { 9, 10, 11, 10, 12, 11, 13, 14, 13, 15};

   double media[], maximo[], minimo[], ewm[], tr[], atr[], rsi[], desplazado[];

   RollingMean(cierres, 3, media);
   RollingMax(cierres, 3, maximo);
   RollingMin(cierres, 3, minimo);
   EwmMedia(cierres, 0.5, 2, ewm);
   TrueRange(altos, bajos, cierres, tr);
   AtrSimple(altos, bajos, cierres, 3, atr);
   RsiEwm(cierres, 2, rsi);
   Desplazar(cierres, 1, desplazado);

   PrintFormat("media=%.4f max=%.4f min=%.4f ewm=%.4f tr=%.4f atr=%.4f rsi=%.4f shift=%.4f",
               media[5], maximo[5], minimo[5], ewm[5], tr[5], atr[5], rsi[5], desplazado[5]);

   // Las primeras barras tienen que ser vacias, no cero: un cero se toma por
   // dato y dispara senales que no existen.
   if(!EsVacio(media[0]) || !EsVacio(desplazado[0]))
     {
      Print("ComprobarIndicadores: FALLO, el warm-up no devuelve vacio");
      return(INIT_FAILED);
     }

   Print("ComprobarIndicadores: OK");
   return(INIT_SUCCEEDED);
  }

void OnTick() {}
//+------------------------------------------------------------------+
