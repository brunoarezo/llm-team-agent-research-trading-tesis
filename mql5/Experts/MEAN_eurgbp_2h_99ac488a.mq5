//+------------------------------------------------------------------+
//| MEAN_eurgbp_2h_99ac488a.mq5                                      |
//| Reversion robusta en EURGBP 2h: distancia a la mediana movil en  |
//| unidades de MAD. Compra cuando la barra previa quedo por debajo  |
//| de -k_entrada y su cierre ya no cae; suelta cuando el cierre     |
//| previo recupera la mediana previa o a hold_max barras.           |
//|                                                                  |
//| MEDIANA Y MAD SON rolling(ventana).median(), NO MEDIAS           |
//|   med = mediana de los ventana cierres; mad = mediana de las     |
//|   ventana ultimas |close - med| (cada una con SU mediana). Con   |
//|   ventana par la mediana es el promedio de los dos centrales,    |
//|   como pandas. mad = 0 da NaN y la entrada es falsa.             |
//|                                                                  |
//| TODO SE LEE UNA BARRA ATRAS                                      |
//|   entries = d.shift(1) < -k  &  close.shift(1) >= close.shift(2);|
//|   la reversion es close.shift(1) >= med.shift(1). El port guarda |
//|   med y d de la barra anterior y los usa en la siguiente.        |
//|                                                                  |
//| EL ANILLO DE DESVIOS LLEVA ESTADO: Calentar()                    |
//|   La MAD necesita las ventana medianas anteriores. Recalcularlas |
//|   en cada barra serian ventana ordenaciones por barra; el port   |
//|   empuja el desvio de cada barra en un anillo y lo calienta      |
//|   repasando la historia previa al arranque desplazado del tester |
//|   (acotada a InpDesde), sin operar. Lo mismo para el estado del  |
//|   bucle de salida.                                               |
//|                                                                  |
//| `entries` ES LA SERIE CRUDA; `exits` SALE DE UN BUCLE PROPIO     |
//|   El bucle entra en su estado con cualquier entrada cruda        |
//|   estando fuera y sale por reversion o plazo. El motor recibe la |
//|   entrada cruda sin filtrar.                                     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 84 VECES                     |
//|   El motor ignora las dos y SIGUE dentro, mientras el bucle del  |
//|   fuente ya quedo fuera. El port lleva ese estado separado del   |
//|   arnes y aplica la guarda: la operacion del motor se cierra con |
//|   la siguiente salida que emita el bucle.                        |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpVentana  = 220;                   // ventana
input double   InpKEntrada = 1.2171202561674985;    // k_entrada
input int      InpHoldMax  = 22;                    // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

//--- Anillo de |close - med| de las ultimas `ventana` barras con mediana.
double   g_dev[];
int      g_n_dev  = 0;
int      g_cur    = 0;

//--- med y d de la barra anterior (las .shift(1) del fuente).
double   g_med_prev    = 0.0;
bool     g_hay_med_prev = false;
double   g_d_prev      = 0.0;
bool     g_hay_d_prev  = false;
datetime g_ultima      = 0;      // ultima barra evaluada

bool     g_en_pos   = false;
int      g_barras   = 0;
bool     g_caliente = false;

int OnInit()
  {
   ArrayResize(g_dev, MathMax(1, InpVentana));
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Mediana de los `n` primeros valores, como pandas (promedio de los dos centrales si n es par).
double Mediana(const double &valores[], const int n)
  {
   double v[];
   ArrayResize(v, n);
   for(int i = 0; i < n; i++) v[i] = valores[i];
   ArraySort(v);
   if(n % 2 == 1) return(v[n / 2]);
   return((v[n / 2 - 1] + v[n / 2]) / 2.0);
  }

bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;
   datetime t = iTime(_Symbol, _Period, desp);
   double c = iClose(_Symbol, _Period, desp);
   if(t == 0 || c <= 0.0) return(false);
   if(t == g_ultima) return(false);              // nunca dos veces la misma barra
   g_ultima = t;

   //--- 1. Senales con lo de la barra anterior.
   double c1 = iClose(_Symbol, _Period, desp + 1);
   double c2 = iClose(_Symbol, _Period, desp + 2);
   bool impulso_agotado = (c1 > 0.0 && c2 > 0.0) && (c1 >= c2);
   entrada = g_hay_d_prev && (g_d_prev < -InpKEntrada) && impulso_agotado;
   bool reversion = g_hay_med_prev && (c1 > 0.0) && (c1 >= g_med_prev);

   //--- 2. El bucle del fuente.
   if(g_en_pos)
     {
      g_barras++;
      if(reversion || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
   else if(entrada)
     {
      g_en_pos = true;
      g_barras = 0;
     }

   //--- 3. med, desvio, mad y d de ESTA barra, para la siguiente.
   g_hay_med_prev = false;
   g_hay_d_prev   = false;
   int n = InpVentana;
   double cs[];
   if(n >= 1 && CopyClose(_Symbol, _Period, desp, n, cs) == n)
     {
      double med = Mediana(cs, n);
      g_med_prev = med;
      g_hay_med_prev = true;

      g_dev[g_cur] = MathAbs(c - med);
      g_cur = (g_cur + 1) % n;
      if(g_n_dev < n) g_n_dev++;

      if(g_n_dev >= n)
        {
         double mad = Mediana(g_dev, n);
         if(mad != 0.0)
           {
            g_d_prev = (c - med) / mad;
            g_hay_d_prev = true;
           }
        }
     }
   else
     {
      //--- Sin mediana el desvio es NaN y la ventana de la MAD se rompe.
      g_n_dev = 0;
      g_cur   = 0;
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("MEAN_99ac488a: calentamiento sobre ", repasadas, " barras previas (desvios: ", g_n_dev,
         ", en posicion: ", g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   //--- Conflicto: 84 barras. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
