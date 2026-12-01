//+------------------------------------------------------------------+
//| PAIR_gbpusd-eurusd_4h_5b865fb5.mq5                               |
//| Reversion del log-spread libra-dolar frente a euro-dolar por     |
//| z-score: largo el spread con z <= -z_entrada, corto con z >=     |
//| z_entrada; sale con |z| <= z_salida o a las hold_max barras.     |
//|                                                                  |
//| LA MEDIA Y LA DESVIACION EXCLUYEN LA BARRA QUE DECIDE            |
//|   `spread.rolling(z_window).mean().shift(1)` y `.std().shift(1)`:|
//|   la ventana de z_window spreads termina en desp+1, y el z usa   |
//|   el spread de la propia barra (desp). Es el patron de           |
//|   `9f1df581`, no el de `041c2087` (que no desplaza).             |
//|   ddof=1: `std()` sin argumento. Desviacion cero = z invalido.   |
//|   La ventana tiene que estar entera: `count().shift(1) >=        |
//|   z_window`. Una ventana que empieza antes de InpDesde no existe,|
//|   como el NaN del inicio del dataset.                            |
//|                                                                  |
//| UMBRALES INCLUSIVOS                                              |
//|   Entrada con `<=`/`>=` sobre z_entrada y salida con             |
//|   `abs(z) <= z_salida`. Margen minimo medido entre |z| y los     |
//|   umbrales: 4,4e-6 (entrada) y 5,1e-5 (salida), contra una       |
//|   diferencia maxima de 5,0e-11 entre el z a dos pasadas y el de  |
//|   pandas.                                                        |
//|                                                                  |
//| UNA BARRA NO VALIDA *SI* CUENTA PLAZO                            |
//|   En posicion el bucle incrementa barras_en_pos en toda barra;   |
//|   solo la salida por z pide z valido. 103 de las 143 aperturas   |
//|   salen por plazo.                                               |
//|                                                                  |
//| SIN CONFLICTOS, POR LA FORMA DEL BUCLE                           |
//|   En posicion hace `continue`: una barra no lleva salida y       |
//|   entrada. Medido sobre las 13.430 barras intersecadas: el&sl,   |
//|   ec&sc, el&sc y ec&sl valen 0; el motor abre 143 veces (73      |
//|   largas, 70 cortas) para 143 entradas. No hace falta guarda.    |
//|                                                                  |
//| EL ESTADO SE RECONSTRUYE DESDE LA HISTORIA                       |
//|   posicion y barras_en_pos dependen de toda la serie, y el tester|
//|   adelanta el arranque sin disparar OnTick. Si el estado no viene|
//|   de la barra anterior, el bucle se replica desde InpDesde.      |
//|                                                                  |
//| Replicado en Python (dos pasadas, bucle y arnes): las mismas 143 |
//| aperturas, con la misma barra de salida, que run_pair_backtest.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpZWindow  = 125;                  // z_window
input double   InpZEntrada = 2.157152183930606;    // z_entrada
input double   InpZSalida  = 0.1934680094986524;   // z_salida
input int      InpHoldMax  = 28;                   // hold_max
input string   InpSimboloB = "EURUSD_TESIS_4H";    // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

//--- Estado del fuente: posicion (1 largo, -1 corto, 0 fuera) y barras_en_pos.
int      g_pos    = 0;
int      g_barras = 0;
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

//--- Media y desviacion muestral (ddof=1) de la ventana que TERMINA en `desp`.
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   datetime t0 = iTime(_Symbol, _Period, desp + n - 1);
   if(t0 <= 0 || t0 < InpDesde) return(false);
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
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

//--- z de la barra `desp`: su spread contra la ventana que termina en desp+1.
bool Zeta(const int desp, double &z)
  {
   double media = 0.0, desv = 0.0, s = 0.0;
   if(!MediaYDesv(desp + 1, InpZWindow, media, desv) || !(desv > 0.0))
      return(false);
   if(!Spread(desp, s))
      return(false);
   z = (s - media) / desv;
   return(true);
  }

//--- Un paso del bucle del fuente sobre la barra `desp`.
void Paso(const int desp, bool &entrada_larga, bool &entrada_corta, bool &salida)
  {
   entrada_larga = false;
   entrada_corta = false;
   salida        = false;

   double z = 0.0;
   bool valido = Zeta(desp, z);

   //--- Una barra no valida entra igual en la rama de posicion. Ver cabecera.
   if(g_pos != 0)
     {
      g_barras++;
      bool por_z      = valido && (MathAbs(z) <= InpZSalida);
      bool por_tiempo = (g_barras >= InpHoldMax);
      if(por_z || por_tiempo)
        {
         salida   = true;
         g_pos    = 0;
         g_barras = 0;
        }
      return;
     }

   if(!valido)
      return;

   if(z <= -InpZEntrada)
     {
      entrada_larga = true;
      g_pos         = 1;
      g_barras      = 0;
     }
   else
      if(z >= InpZEntrada)
        {
         entrada_corta = true;
         g_pos         = -1;
         g_barras      = 0;
        }
  }

//--- Replica el bucle desde la barra mas vieja posterior a InpDesde hasta la
//--- 2. Ver la cabecera: el tester no dispara OnTick sobre esa historia.
void Reconstruir(void)
  {
   g_pos    = 0;
   g_barras = 0;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      bool el = false, ec = false, sa = false;
      Paso(d, el, ec, sa);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- El estado tiene que venir de la barra inmediatamente anterior.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada_larga = false, entrada_corta = false, salida = false;
   Paso(1, entrada_larga, entrada_corta, salida);

   //--- El `continue` del fuente excluye salida y entrada en la misma barra:
   //--- 0 conflictos medidos. No hay guarda que poner.
   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
