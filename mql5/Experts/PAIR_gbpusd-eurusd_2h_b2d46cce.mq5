//+------------------------------------------------------------------+
//| PAIR_gbpusd-eurusd_2h_b2d46cce.mq5                               |
//| Reversion del spread libra-dolar frente a euro-dolar en 2h con   |
//| umbral de entrada asimetrico, confirmacion en dos barras y corte |
//| por deriva del residuo.                                          |
//|                                                                  |
//| LA ENTRADA EXIGE DOS BARRAS SEGUIDAS DISLOCADAS                  |
//|   `dislocado_barato = (z < -z_entrada) & (z.shift(1) < -z_entrada)`|
//|   En MQL5: el z del indice 1 Y el del indice 2, los dos          |
//|   calculados con su propia ventana de 197. Si el de la barra 2   |
//|   es NaN la comparacion de pandas da False, asi que aqui una     |
//|   ventana incompleta en la barra 2 tumba la entrada.             |
//|                                                                  |
//| EL UMBRAL DE ENTRADA NO ES SIMETRICO                             |
//|   Largo con z < -z_entrada; corto con z > z_entrada * asim.      |
//|   Con asim = 1,4578 el lado corto pide 1,786 contra 1,225 del    |
//|   largo. Y z_stop = z_entrada * asim + 1,5 se calcula aqui a     |
//|   partir de los dos inputs, como en el fuente: no es parametro.  |
//|                                                                  |
//| UNA BARRA INVALIDA CUENTA PLAZO PERO NO PUEDE SALIR              |
//|   `if isnan(z): if pos != 0: barras += 1; continue`. El contador |
//|   avanza y la comprobacion de hold_max espera a la siguiente     |
//|   barra valida.                                                  |
//|                                                                  |
//| SALIDA Y ENTRADA EN LA MISMA BARRA: EL MOTOR NO ABRE             |
//|   El fuente comprueba la salida y despues, sin `else`, la        |
//|   entrada. Medido con run_pair_backtest sobre las 25.615 barras  |
//|   intersecadas: 585 entradas y 349 barras de conflicto (347 del  |
//|   mismo sentido, 2 contrarias) producen 236 aperturas, o sea     |
//|   585 - 349. En las 349 el motor no abre nada; de salidas, solo  |
//|   ejecuta las 2 contrarias. Aqui: mismo sentido, ni cierra ni    |
//|   abre; contrarias, solo Cerrar(). La maquina de estados del     |
//|   fuente se replica igual aunque el arnes quede plano.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpNZ        = 197;                  // n_z
input double   InpZEntrada  = 1.2254128130474646;   // z_entrada
input double   InpAsim      = 1.4578403503322448;   // asim
input double   InpZSalida   = 0.16788249505902086;  // z_salida
input int      InpHoldMax   = 47;                   // hold_max
input string   InpSimboloB  = "EURUSD_TESIS_2H";    // segunda pata
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: pos / barras_en_pos.
int posicion = 0;
int dentro   = 0;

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

//--- z-score de la barra `desp`. Falso = NaN: ventana incompleta o
//--- desvio cero, que el fuente convierte en NaN con replace(0.0, nan).
bool ZEn(const int desp, double &z)
  {
   double media = 0.0, desv = 0.0, s = 0.0;
   if(!MediaYDesv(desp, InpNZ, 1, media, desv) || desv <= 0.0)
      return(false);
   if(!Spread(desp, s))
      return(false);
   z = (s - media) / desv;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double z = 0.0;
   if(!ZEn(1, z))
     {
      //--- NaN: el contador avanza, pero no se sale por plazo.
      if(posicion != 0) dentro++;
      return;
     }

   //--- z de la barra anterior para la confirmacion. Si es NaN, la
   //--- comparacion de pandas da False y no hay entrada.
   double z_prev = 0.0;
   bool   hay_prev = ZEn(2, z_prev);

   double umbral_corto = InpZEntrada * InpAsim;
   double z_stop       = umbral_corto + 1.5;

   bool barato = hay_prev && (z < -InpZEntrada)  && (z_prev < -InpZEntrada);
   bool caro   = hay_prev && (z >  umbral_corto) && (z_prev >  umbral_corto);

   int  pos_previa = posicion;
   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 1)
     {
      dentro++;
      if(MathAbs(z) < InpZSalida || dentro >= InpHoldMax
         || MathAbs(z) > z_stop)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else if(posicion == -1)
     {
      dentro++;
      if(MathAbs(z) < InpZSalida || dentro >= InpHoldMax
         || MathAbs(z) > z_stop)
        { salida = true; posicion = 0; dentro = 0; }
     }

   //--- Sin `else`: la entrada se evalua en la misma barra de la salida.
   if(posicion == 0)
     {
      if(barato)
        { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(caro)
        { entrada_corta = true; posicion = -1; dentro = 0; }
     }

   //--- Ver la cabecera: en las barras de conflicto el motor no abre.
   //--- Del mismo sentido tampoco cierra; contrarias, solo cierra.
   if(salida && (entrada_larga || entrada_corta))
     {
      bool mismo_sentido = (entrada_larga && pos_previa == 1)
                        || (entrada_corta && pos_previa == -1);
      if(!mismo_sentido)
         arnes.Cerrar();
      return;
     }

   if(salida)         arnes.Cerrar();
   if(entrada_larga)  arnes.AbrirSpread(true);
   if(entrada_corta)  arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
