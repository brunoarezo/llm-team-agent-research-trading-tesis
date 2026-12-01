//+------------------------------------------------------------------+
//| PAIR_eurjpy-gbpjpy_4h_66554e37.mq5                               |
//| Reversion del log-spread EURJPY/GBPJPY por z-score.              |
//|                                                                  |
//| SE PARECE AL DE AUDJPY/GBPJPY Y NO ES IGUAL                      |
//|   Dos diferencias, las dos invisibles en el resultado hasta que   |
//|   se cuentan las operaciones:                                     |
//|                                                                  |
//|   1) `std()` SIN argumento es ddof=1 —divide por V-1—, no ddof=0. |
//|      El otro par usa ddof=0. Con V=133 la diferencia es un 0,4%   |
//|      en la desviacion; basta para mover las entradas al filo.     |
//|                                                                  |
//|   2) NO hay .shift(1): la media y la desviacion INCLUYEN la barra |
//|      que decide. La ventana es [i-V+1, i], no [i-V, i-1].         |
//|                                                                  |
//| EL CONTADOR CORRE AUNQUE EL Z SEA NaN                             |
//|   El fuente hace `barras_en_pos += 1` en la rama del NaN y sigue: |
//|   el plazo AVANZA pero NO puede vencer en esa barra. No es lo     |
//|   mismo que saltar la barra entera, y no es lo mismo que dejar    |
//|   vencer el plazo: son tres conductas distintas y hay que elegir  |
//|   la del fuente.                                                  |
//|                                                                  |
//| La barra de B se lee por marca de tiempo. Ver TesisArnesPar.mqh.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana        = 133;                 // ventana del z
input double   InpUmbralEntrada  = 1.6955611623362437;  // umbral_entrada
input double   InpUmbralSalida   = 0.643976970386259;   // umbral_salida
input int      InpHoldMax        = 145;                 // hold_max
input string   InpSimboloB       = "GBPJPY_TESIS_4H";
input string   InpSalida         = "trades_mt5.csv";
input datetime InpDesde          = D'2018.01.01';
input datetime InpHasta          = D'2026.05.09';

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
//| z de la barra 1 con la ventana que la INCLUYE, ddof=1.           |
//+------------------------------------------------------------------+
bool ZScore(double &z)
  {
   double s[];
   ArrayResize(s, InpVentana);
   for(int k = 0; k < InpVentana; k++)
     {
      int desp = InpVentana - k;             // k=V-1 -> barra 1 (la que decide)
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
   double desv = MathSqrt(sc / (InpVentana - 1));   // ddof=1: divide por V-1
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

   double z = 0.0;
   if(!ZScore(z))
     {
      //--- La rama del NaN del fuente: el contador avanza, el plazo no vence.
      dentro = (posicion != 0) ? dentro + 1 : 0;
      return;
     }

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(z < -InpUmbralEntrada)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpUmbralEntrada)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      dentro++;
      if(MathAbs(z) < InpUmbralSalida || dentro >= InpHoldMax)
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
