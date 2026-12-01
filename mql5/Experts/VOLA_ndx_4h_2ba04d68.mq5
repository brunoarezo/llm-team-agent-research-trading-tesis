//+------------------------------------------------------------------+
//| VOLA_ndx_4h_2ba04d68.mq5                                         |
//| Port de "Provision de liquidez al rebalanceo de volatilidad del  |
//| Nasdaq: compra tras jornada de expansion de rango seguida de     |
//| contraccion".                                                     |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL DIVISOR DEL RANGO PERCENTIL ES LA VENTANA ENTERA, CON NaN     |
//|   `rv.rolling(500, min_periods=36).apply(lambda x:              |
//|    (x < x[-1]).mean(), raw=True)`                                 |
//|                                                                  |
//|   `rolling.apply` entrega la ventana COMPLETA, NaN incluidos, y  |
//|   `.mean()` divide entre su longitud. Las comparaciones contra   |
//|   NaN dan False, asi que los huecos cuentan en el denominador    |
//|   pero nunca en el numerador.                                     |
//|                                                                  |
//|   Medido: dividir entre los valores validos en vez de entre la   |
//|   ventana entera daba 170 entradas contra las 169 reales. Una    |
//|   sola operacion de diferencia, y el emparejamiento se cae.       |
//|                                                                  |
//|   Es distinto de VOLA_ni225_4h_1e4073be, donde min_periods       |
//|   IGUALA la ventana: alli nunca hay NaN dentro y los dos         |
//|   divisores coinciden. Aqui min_periods es 36 sobre 500.          |
//|                                                                  |
//| LA VENTANA SE ENCOGE AL PRINCIPIO                                 |
//|   Con min_periods=36, en cuanto hay 36 volatilidades validas ya  |
//|   hay percentil, sobre las barras que haya. El divisor es        |
//|   entonces el numero de barras disponibles, no 500.               |
//|                                                                  |
//| EL NIVEL DE SALIDA SE CONGELA AL ENTRAR                           |
//|   `nivel_pico_activo = pico_vals[i]` en la barra de entrada. La  |
//|   salida temprana compara la volatilidad de cada barra contra    |
//|   ESE pico, no contra el pico movil de la barra en curso.         |
//|                                                                  |
//| `entries` ESTA FILTRADA POR EL ESTADO                             |
//|   El bucle escribe `entries_arr[i]` solo al entrar de verdad, y  |
//|   entradas y salidas salen del mismo if/else: no coinciden nunca.|
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNRv       = 18;                   // ventana de la volatilidad (n_rv)
input int      InpNPico     = 60;                   // ventana del pico (n_pico)
input double   InpPercAlto  = 0.7076446259946965;   // percentil que marca pico alto (percentil_alto)
input double   InpCaidaRat  = 0.5754289879996911;   // contraccion exigida (caida_ratio)
input int      InpHoldBars  = 34;                   // plazo maximo (hold_bars)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

// Fija del fuente: la ventana del percentil historico.
#define VENTANA_PERCENTIL 500

CTesisArnes arnes;

bool   siguiendo = false;
int    barras_dentro = 0;
double nivel_pico = 0.0;
bool   hay_nivel = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Calcula, para la barra 1: la volatilidad, el pico de las ultimas |
//| n_pico y el maximo del rango percentil en esa misma ventana.     |
//+------------------------------------------------------------------+
bool Volatilidades(double &rv_actual, double &pico, double &pico_percentil)
  {
   // rv en los desplazamientos 1..(n_pico + 500 - 1); cada uno necesita n_rv
   // retornos, y cada retorno un cierre extra.
   int prof = InpNPico + VENTANA_PERCENTIL - 1;
   int M = prof + InpNRv + 1;

   double c[];
   int got = CopyClose(_Symbol, _Period, 1, M, c);
   if(got <= InpNRv + InpNPico) return(false);
   // c[got-1] es la barra 1; c[0] la mas vieja.

   double lr[];
   ArrayResize(lr, got);
   lr[0] = 0.0;
   bool valido_lr[];
   ArrayResize(valido_lr, got);
   valido_lr[0] = false;
   for(int k = 1; k < got; k++)
     {
      if(c[k - 1] <= 0.0 || c[k] <= 0.0) return(false);
      lr[k] = MathLog(c[k] / c[k - 1]);
      valido_lr[k] = true;
     }

   double rv[];
   bool hay_rv[];
   ArrayResize(rv, got);
   ArrayResize(hay_rv, got);
   for(int k = 0; k < got; k++) { rv[k] = 0.0; hay_rv[k] = false; }
   for(int k = InpNRv; k < got; k++)
     {
      double m = 0.0;
      for(int j = k - InpNRv + 1; j <= k; j++) m += lr[j];
      m /= InpNRv;
      double s2 = 0.0;
      for(int j = k - InpNRv + 1; j <= k; j++)
        {
         double d = lr[j] - m;
         s2 += d * d;
        }
      rv[k] = MathSqrt(s2 / (InpNRv - 1));
      hay_rv[k] = true;
     }

   int ultimo = got - 1;
   if(!hay_rv[ultimo]) return(false);
   rv_actual = rv[ultimo];

   // Pico de rv en las ultimas n_pico barras (incluye la barra 1).
   pico = 0.0;
   for(int k = ultimo - InpNPico + 1; k <= ultimo; k++)
     {
      if(k < 0 || !hay_rv[k]) return(false);
      if(rv[k] > pico) pico = rv[k];
     }
   if(pico <= 0.0) return(false);

   // Maximo del rango percentil en esa misma ventana.
   pico_percentil = -1.0;
   for(int k = ultimo - InpNPico + 1; k <= ultimo; k++)
     {
      int desde = k - VENTANA_PERCENTIL + 1;
      if(desde < 0) desde = 0;
      int largo = k - desde + 1;              // la ventana se encoge al principio

      int validos = 0, menores = 0;
      for(int j = desde; j <= k; j++)
        {
         if(hay_rv[j]) validos++;
         // Los NaN nunca son menores: la comparacion da False.
         if(hay_rv[j] && rv[j] < rv[k]) menores++;
        }
      if(validos < InpNRv * 2) continue;      // min_periods = n_rv * 2

      // EL DIVISOR ES LA VENTANA ENTERA, no `validos`.
      double p = (double)menores / largo;
      if(p > pico_percentil) pico_percentil = p;
     }
   return(pico_percentil >= 0.0);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double rv, pico, pico_percentil;
   bool hay = Volatilidades(rv, pico, pico_percentil);

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      // Contra el pico CONGELADO en la entrada, no contra el pico movil.
      bool reanuda = hay && hay_nivel && rv >= nivel_pico;
      if(barras_dentro >= InpHoldBars || reanuda)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
         hay_nivel = false;
        }
     }
   else
     {
      bool cruda = hay
                   && pico_percentil >= InpPercAlto
                   && (rv / pico) <= InpCaidaRat;
      if(cruda)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
         nivel_pico = pico;
         hay_nivel = true;
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
