//+------------------------------------------------------------------+
//| PAIR_usdcad-usdchf_2h_2daabbe4.mq5                               |
//| Reversion del spread dolar-canadiense frente a dolar-franco por  |
//| cruce del z-score, con stop por z extremo.                       |
//|                                                                  |
//| LA ENTRADA ES UN CRUCE, NO UN NIVEL                              |
//|   `cruce_abajo = z < -u & z_prev >= -u`: el z de la barra 1      |
//|   cruza el umbral que el de la barra 2 aun no habia cruzado.     |
//|   Los DOS z tienen que existir. Un port que entrara por nivel    |
//|   abriria en todas las barras siguientes al cruce.               |
//|                                                                  |
//| LA SALIDA SE EVALUA ANTES QUE LA ENTRADA, SIN `elif`             |
//|   `if posicion == 1: ... ; if posicion == 0: ...`. Tras salir,   |
//|   la misma barra puede volver a entrar. Medido en Python: 1      |
//|   barra de 25.614 (2018-02-06 20:00) lleva `sc` y `ec` a la vez. |
//|   El motor NO cierra ni abre ahi: el corto sigue vivo hasta el   |
//|   `sc` siguiente (624 aperturas para 625 entradas). Con salida y |
//|   entrada contrarias en la misma barra (plazo cumplido y cruce   |
//|   al otro lado, posible pero no ocurre en los datos) el motor    |
//|   solo cierra. La guarda de abajo replica los dos casos; la      |
//|   maquina de estados del fuente se replica igual (posicion 1 y   |
//|   contador a cero aunque el arnes siga con la posicion vieja).   |
//|                                                                  |
//| UN z INVALIDO NO SALTA LA BARRA                                  |
//|   No hay `continue`: con z NaN el contador avanza y la salida    |
//|   por plazo SI se ejecuta; solo las condiciones de z se apagan.  |
//|                                                                  |
//| ddof=0: `std(ddof=0)` divide por V. Desviacion cero = z NaN.     |
//| SIN shift en la ventana: incluye la barra que decide.            |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana        = 86;                  // ventana
input double   InpUmbralEntrada  = 1.1905412742510457;  // umbral_entrada
input double   InpUmbralSalida   = 0.49157000830567554; // umbral_salida
input double   InpUmbralStop     = 4.750082185869478;   // umbral_stop
input int      InpHoldMax        = 111;                 // hold_max
input string   InpSimboloB       = "USDCHF_TESIS_2H";   // segunda pata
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

//--- z-score de la barra `desp`. Falso = NaN (ventana incompleta o desv 0).
bool ZEn(const int desp, double &z)
  {
   double media = 0.0, desv = 0.0, s = 0.0;
   if(!MediaYDesv(desp, InpVentana, 0, media, desv) || desv <= 0.0)   // ddof=0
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

   double z = 0.0, z_prev = 0.0;
   bool hay_z    = ZEn(1, z);
   bool hay_prev = ZEn(2, z_prev);
   bool valido   = hay_z && hay_prev;

   bool cruce_abajo  = valido && (z < -InpUmbralEntrada) && (z_prev >= -InpUmbralEntrada);
   bool cruce_arriba = valido && (z >  InpUmbralEntrada) && (z_prev <=  InpUmbralEntrada);

   int  pos_previa = posicion;
   bool entrada_larga = false, entrada_corta = false, salida = false;

   //--- La barra NO se salta con z invalido: solo se apagan sus condiciones.
   if(posicion == 1)
     {
      dentro++;
      bool salir = false;
      if(hay_z && MathAbs(z) < InpUmbralSalida)   salir = true;
      else if(hay_z && z < -InpUmbralStop)        salir = true;
      else if(dentro >= InpHoldMax)               salir = true;
      if(salir)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else if(posicion == -1)
     {
      dentro++;
      bool salir = false;
      if(hay_z && MathAbs(z) < InpUmbralSalida)   salir = true;
      else if(hay_z && z > InpUmbralStop)         salir = true;
      else if(dentro >= InpHoldMax)               salir = true;
      if(salir)
        { salida = true; posicion = 0; dentro = 0; }
     }

   //--- `if`, no `elif`: la barra que sale puede volver a entrar.
   if(posicion == 0)
     {
      if(cruce_abajo)        { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(cruce_arriba)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }

   //--- Salida y entrada en la misma barra: ver la cabecera. Del mismo
   //--- sentido el motor ignora las dos; contrarias, solo cierra. Nunca se
   //--- abre en esa barra.
   if(salida && (entrada_larga || entrada_corta))
     {
      bool mismo_sentido = (entrada_larga && pos_previa == 1)
                        || (entrada_corta && pos_previa == -1);
      if(!mismo_sentido)
         arnes.Cerrar();
      return;
     }

   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
