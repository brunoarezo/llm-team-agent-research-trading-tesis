//+------------------------------------------------------------------+
//| PAIR_gbpusd-eurusd_4h_9f1df581.mq5                               |
//| Reversion del spread libra-dolar frente a euro-dolar por z-score |
//| del residuo, con exigencia de dislocacion reciente y giro        |
//| directo entre lados.                                             |
//|                                                                  |
//| TODO SE DECIDE CON LA BARRA ANTERIOR (shift(1))                  |
//|   El fuente calcula z sobre la ventana que INCLUYE la barra i,   |
//|   pero la senal de la barra i usa `z.shift(1)`: el z de i-1. En  |
//|   MQL5 la senal de la ultima barra cerrada (indice 1) se toma    |
//|   del z de la barra 2. Y la ventana necesita V barras a partir   |
//|   de ahi, no de la 1.                                            |
//|                                                                  |
//| LA DISLOCACION MIRA 16 BARRAS MAS ATRAS DEL z DESPLAZADO         |
//|   `variacion = z.diff(B).abs()` y despues `.shift(1)`:           |
//|   |z[i-1] - z[i-1-B]|. En MQL5, |Z(2) - Z(2 + B)| con B = 16.    |
//|   Hacen falta DOS z completos, y `valid` exige los dos.          |
//|                                                                  |
//| UNA BARRA NO VALIDA CUENTA PLAZO Y PUEDE SALIR POR PLAZO         |
//|   Al reves que en los otros pares: en la rama `not valid` el     |
//|   fuente incrementa el contador Y sale si llego al maximo. No    |
//|   hay entradas en esa rama.                                      |
//|                                                                  |
//| EL GIRO CIERRA Y ABRE EN LA MISMA BARRA, Y EL MOTOR SOLO CIERRA  |
//|   Estando largo, `entrada_corto_raw` fuerza la salida y, si no   |
//|   hubo reversion, marca la entrada corta EN LA MISMA BARRA.      |
//|   Medido en Python: 2 barras de 12.812 (2021-09-28 16:00 y       |
//|   2022-02-03 20:00) llevan `sc` y `el` a la vez. El motor cierra |
//|   el corto en esa barra y NO abre el largo (280 aperturas para   |
//|   282 entradas): la salida contraria pasa, la entrada se pierde. |
//|   La maquina de estados del fuente si se cree largo, y su        |
//|   siguiente `sl` no cierra nada. Por eso aqui, con salida y      |
//|   entrada en la misma barra, solo se llama a Cerrar() y el       |
//|   estado del fuente se replica igual.                            |
//|                                                                  |
//| La salida por reversion es con igualdad: `abs(z) <= umbral`.     |
//| ddof=1, `std.replace(0, nan)`: desviacion cero = z invalido.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana           = 125;                 // ventana
input double   InpUmbralZEntrada    = 1.0189126756071238;  // umbral_z_entrada
input double   InpUmbralZSalida     = 0.762890904386253;   // umbral_z_salida
input int      InpBarrasDislocacion = 16;                  // barras_dislocacion
input int      InpBarrasMaxEspera   = 60;                  // barras_max_espera
input string   InpSimboloB          = "EURUSD_TESIS_4H";   // segunda pata
input string   InpSalida            = "trades_mt5.csv";
input datetime InpDesde             = D'2018.01.01';
input datetime InpHasta             = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: en_largo / en_corto / barras_en_pos.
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
   if(!MediaYDesv(desp, InpVentana, 1, media, desv) || desv <= 0.0)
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

   //--- shift(1): la senal de la barra 1 usa el z de la 2, y la dislocacion
   //--- compara ese z con el de B barras antes.
   double z = 0.0, z_atras = 0.0;
   bool valid = ZEn(2, z) && ZEn(2 + InpBarrasDislocacion, z_atras);

   int  pos_previa = posicion;
   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(!valid)
     {
      //--- Sin datos validos: cuenta plazo y sale por plazo. Nada mas.
      if(posicion != 0)
        {
         dentro++;
         if(dentro >= InpBarrasMaxEspera)
           { salida = true; posicion = 0; dentro = 0; }
        }
     }
   else
     {
      double variacion = MathAbs(z - z_atras);
      bool cond_dislocacion = (variacion >= InpUmbralZEntrada);
      bool entrada_largo_raw = cond_dislocacion && (z <= -InpUmbralZEntrada);
      bool entrada_corto_raw = cond_dislocacion && (z >= InpUmbralZEntrada);
      bool salida_por_reversion = (MathAbs(z) <= InpUmbralZSalida);

      bool salir_por_tiempo = false;
      if(posicion != 0)
        {
         dentro++;
         if(dentro >= InpBarrasMaxEspera)
            salir_por_tiempo = true;
        }

      if(posicion == 1)
        {
         if(salida_por_reversion || entrada_corto_raw || salir_por_tiempo)
           {
            salida = true; posicion = 0; dentro = 0;
            if(entrada_corto_raw && !salida_por_reversion)
              { entrada_corta = true; posicion = -1; dentro = 0; }
           }
        }
      else if(posicion == -1)
        {
         if(salida_por_reversion || entrada_largo_raw || salir_por_tiempo)
           {
            salida = true; posicion = 0; dentro = 0;
            if(entrada_largo_raw && !salida_por_reversion)
              { entrada_larga = true; posicion = 1; dentro = 0; }
           }
        }
      else
        {
         if(entrada_largo_raw && !entrada_corto_raw)
           { entrada_larga = true; posicion = 1; dentro = 0; }
         else if(entrada_corto_raw && !entrada_largo_raw)
           { entrada_corta = true; posicion = -1; dentro = 0; }
        }
     }

   //--- Salida y entrada en la misma barra: ver la cabecera. Del mismo
   //--- sentido el motor ignora las dos; contrarias (el giro, lo unico que
   //--- produce este fuente) solo cierra. Nunca se abre en esa barra.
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
