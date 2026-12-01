//+------------------------------------------------------------------+
//| PAIR_audusd-gbpusd_2h_bb35d60b.mq5                               |
//| Reversion del spread aussie-dolar frente a libra-dolar en 2h por |
//| z-score del log-cociente, con filtro de dispersion minima: solo  |
//| se entra si la desviacion supera su propia mediana movil.        |
//|                                                                  |
//| EL BUFFER DE DESVIACIONES SE RECONSTRUYE, NO SE ACUMULA          |
//|   `desv.rolling(389, min_periods=389).median()` necesita las 389 |
//|   desviaciones anteriores, y cada una su ventana de 184 barras.  |
//|   El tester adelanta el arranque para tener historia y no        |
//|   dispara OnTick sobre esas ~100 barras, asi que un buffer       |
//|   llenado "al pasar" arrancaria corrido y la mediana saldria de  |
//|   otro conjunto (la trampa de decisions/0122, la misma que       |
//|   mordio a `02520e69`). Aqui, si el buffer no termina en la      |
//|   barra anterior a la que se procesa, se rehace desde la         |
//|   historia del grafico, que el tester SI tiene cargada.          |
//|                                                                  |
//| min_periods = ventana: LA MEDIANA ES TODO O NADA                 |
//|   Al ser min_periods igual al tamano de la ventana, pandas exige |
//|   las 389 desviaciones no nulas: una sola NaN dentro deja la     |
//|   mediana en NaN. Por eso el buffer guarda tambien las invalidas |
//|   (como 0,0) en su posicion, en vez de saltarlas: saltarlas      |
//|   adelantaria la mediana varias barras.                          |
//|                                                                  |
//| UNA BARRA INVALIDA CUENTA PLAZO Y PUEDE SALIR POR PLAZO          |
//|   El bloque de salida esta FUERA de la comprobacion de validez:  |
//|   `barras_en_pos += 1` y despues `(es_valido and z >= 0) or      |
//|   barras_en_pos >= hold_max`. La entrada, en cambio, exige       |
//|   `es_valido and disp_ok`. La salida es con `>= 0` / `<= 0`,     |
//|   igualdad incluida; la entrada con `<` / `>` estrictos.         |
//|                                                                  |
//| SALIDA Y ENTRADA EN LA MISMA BARRA: EL MOTOR NO HACE NADA        |
//|   Medido con run_pair_backtest sobre las 25.615 barras           |
//|   intersecadas: 194 entradas y 37 barras de conflicto -las 37    |
//|   del MISMO sentido (18 el&sl, 19 ec&sc), ninguna contraria-     |
//|   producen 157 aperturas, o sea 194 - 37, y ninguna salida cae   |
//|   en esas barras. La guarda replica las dos cosas.               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpVentana     = 184;                 // ventana
input double   InpUmbralZ     = 1.5556493713244506;  // umbral_z
input int      InpVentanaDisp = 389;                 // ventana_disp
input int      InpHoldMax     = 44;                  // hold_max
input string   InpSimboloB    = "GBPUSD_TESIS_2H";   // segunda pata
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: posicion / barras_en_pos.
int posicion = 0;
int dentro   = 0;

//--- Desviaciones de las ultimas InpVentanaDisp barras, la mas reciente al
//--- final y 0,0 donde pandas tenia NaN. `g_ultima` es la hora de la ultima
//--- barra que entro: si no coincide con la barra anterior, el buffer no
//--- representa la ventana de pandas y se rehace.
double   g_desv[];
int      g_nd     = 0;
datetime g_ultima = 0;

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

//--- Desviacion de la barra `desp`, o 0,0 si pandas tendria NaN.
double DesvEn(const int desp)
  {
   double m = 0.0, d = 0.0;
   if(!MediaYDesv(desp, InpVentana, 1, m, d) || d <= 0.0)
      return(0.0);
   return(d);
  }

void EmpujarDesv(const double v)
  {
   if(g_nd < InpVentanaDisp)
     {
      ArrayResize(g_desv, g_nd + 1);
      g_desv[g_nd] = v; g_nd++;
      return;
     }
   for(int k = 1; k < g_nd; k++) g_desv[k - 1] = g_desv[k];
   g_desv[g_nd - 1] = v;
  }

//--- Rehace el buffer con las desviaciones de desp = InpVentanaDisp..2, en
//--- orden cronologico. La de desp = 1 la empuja OnTick.
void ReconstruirDesv(void)
  {
   ArrayResize(g_desv, 0);
   g_nd = 0;
   for(int d = InpVentanaDisp; d >= 2; d--)
      EmpujarDesv(DesvEn(d));
  }

//--- Mediana de la ventana entera. Falso = NaN: faltan barras o hay alguna
//--- desviacion invalida dentro, que con min_periods completo basta para
//--- que pandas no de valor.
bool MedianaDesv(double &mediana)
  {
   if(g_nd < InpVentanaDisp)
      return(false);
   for(int k = 0; k < g_nd; k++)
      if(g_desv[k] <= 0.0)
         return(false);
   double v[];
   ArrayResize(v, g_nd);
   ArrayCopy(v, g_desv, 0, 0, g_nd);
   ArraySort(v);
   int m = g_nd / 2;
   mediana = (g_nd % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- Ver la cabecera: el buffer tiene que ser la ventana de ESTA barra.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      ReconstruirDesv();
   g_ultima = iTime(_Symbol, _Period, 1);

   double media = 0.0, desv = 0.0, s1 = 0.0;
   bool es_valido = MediaYDesv(1, InpVentana, 1, media, desv) && desv > 0.0
                    && Spread(1, s1);

   //--- La desviacion entra en el buffer valida o no: su POSICION cuenta.
   EmpujarDesv(es_valido ? desv : 0.0);

   double z = 0.0;
   if(es_valido)
      z = (s1 - media) / desv;

   //--- filtro_dispersion = desv > mediana. Con mediana NaN, pandas da
   //--- False, no NaN: el filtro solo bloquea entradas.
   double mediana = 0.0;
   bool disp_ok = es_valido && MedianaDesv(mediana) && (desv > mediana);

   int  pos_previa = posicion;
   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 1)
     {
      dentro++;
      if((es_valido && z >= 0.0) || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else if(posicion == -1)
     {
      dentro++;
      if((es_valido && z <= 0.0) || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   //--- Sin `else`: la entrada se evalua en la misma barra de la salida.
   if(posicion == 0 && es_valido && disp_ok)
     {
      if(z < -InpUmbralZ)
        { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(z > InpUmbralZ)
        { entrada_corta = true; posicion = -1; dentro = 0; }
     }

   //--- Ver la cabecera: en las 37 barras de conflicto -todas del mismo
   //--- sentido- el motor ni cierra ni abre. La rama contraria no llega a
   //--- darse en este fuente, pero se deja igual que en los otros pares.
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
