//+------------------------------------------------------------------+
//| PAIR_audjpy-gbpjpy_4h_eb7f136f.mq5                               |
//| Reversion a la media del log-ratio AUDJPY/GBPJPY por z-score.    |
//|                                                                  |
//| Entra cuando el z se aleja mas de entry_z y sale cuando vuelve   |
//| por dentro de exit_z o se agota el plazo. Largo el SPREAD =      |
//| comprar A y vender B.                                            |
//|                                                                  |
//| LOS TRES DESPLAZAMIENTOS QUE HAY QUE NO CONFUNDIR                |
//|   El fuente calcula la media y la desviacion con .shift(1) pero  |
//|   NO desplaza el log-ratio:                                      |
//|                                                                  |
//|       z_i = (lr_i - media(lr_{i-V}..lr_{i-1}))                   |
//|                    / desv(lr_{i-V}..lr_{i-1})                    |
//|                                                                  |
//|   O sea: numerador de la barra que decide, momentos de la        |
//|   ventana que TERMINA una barra antes. Alinear los tres al mismo |
//|   tramo —el error natural— mete la barra actual en su propia     |
//|   media y encoge el z justo cuando mas se aleja, que es cuando   |
//|   dispara.                                                       |
//|                                                                  |
//| ddof=0, NO ddof=1                                                |
//|   `std(ddof=0)` divide por V, no por V-1. Con V=36 la diferencia |
//|   es un 1,4% en la desviacion, suficiente para mover entradas    |
//|   cerca del umbral. MQL5 no tiene desviacion "por defecto": se   |
//|   escribe el divisor, y hay que escribir el correcto.            |
//|                                                                  |
//| min_periods=ventana MAS shift(1)                                 |
//|   El primer z valido cae en la barra V, no en la V-1: el rolling |
//|   necesita V barras y el shift consume una mas. Por eso el EA    |
//|   pide V+1 cierres y no opera si no los tiene.                   |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES PROPIA, NO LA DEL ARNES                 |
//|   `posicion` del fuente decide las SENALES; el arnes decide si   |
//|   la orden se pudo ejecutar. Si una pata quedara huerfana en la  |
//|   etapa 2, Python seguiria creyendose dentro y el arnes no, y    |
//|   copiar el estado del arnes silenciaria justo esa divergencia   |
//|   en vez de mostrarla.                                           |
//|                                                                  |
//| LA BARRA DE B, POR MARCA DE TIEMPO                               |
//|   La lee el arnes con iBarShift exacto. Si falta, el z queda     |
//|   invalido —igual que un NaN en Python— y esa barra no entra ni  |
//|   sale por reversion, aunque el plazo si puede vencer. Es la     |
//|   misma conducta que `valido` en el fuente.                      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana  = 36;                  // ventana del z (ventana)
input double   InpEntryZ   = 2.93205823237314;    // umbral de entrada (entry_z)
input double   InpExitZ    = 0.7148633378584662;  // umbral de salida (exit_z)
input int      InpHoldMax  = 60;                  // plazo maximo (hold_max)
input string   InpSimboloB = "GBPJPY_TESIS_4H";   // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

int  posicion = 0;      // 0 plano, 1 largo el spread, -1 corto el spread
int  dentro   = 0;      // barras transcurridas desde la entrada

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| z-score del log-ratio en la barra 1. Falso = NaN en Python.      |
//+------------------------------------------------------------------+
bool ZScore(double &z)
  {
   int total = InpVentana + 1;                 // V de ventana + la que decide
   double lr[];
   ArrayResize(lr, total);

   for(int k = 0; k < total; k++)
     {
      int s = total - k;                       // k=0 -> barra i-V ; k=V -> barra i
      double ca = iClose(_Symbol, _Period, s);
      if(ca <= 0.0)
         return(false);
      double cb = 0.0;
      if(!arnes.CierreDeB(iTime(_Symbol, _Period, s), cb))
         return(false);
      lr[k] = MathLog(ca) - MathLog(cb);
     }

   //--- Media y desviacion SOLO de lr[0..V-1]: la barra que decide queda fuera.
   double suma = 0.0;
   for(int k = 0; k < InpVentana; k++)
      suma += lr[k];
   double media = suma / InpVentana;

   double sc = 0.0;
   for(int k = 0; k < InpVentana; k++)
      sc += (lr[k] - media) * (lr[k] - media);
   double desv = MathSqrt(sc / InpVentana);     // ddof=0: divide por V
   if(desv <= 0.0)
      return(false);

   z = (lr[InpVentana] - media) / desv;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double z = 0.0;
   bool valido = ZScore(z);

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(valido && z < -InpEntryZ)
        { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(valido && z > InpEntryZ)
        { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else
     {
      //--- Se cuenta ANTES de comprobar: la barra siguiente a la entrada es la
      //--- primera, igual que `i - barra_entrada` vale 1 ahi en el fuente.
      dentro++;
      bool reversion = valido && MathAbs(z) < InpExitZ;
      if(reversion || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   //--- Salidas antes que entradas, como el motor.
   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
