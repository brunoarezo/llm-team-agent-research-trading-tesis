//+------------------------------------------------------------------+
//| MEAN_ndx_4h_9bd516db.mq5                                         |
//| Port de "Compra de la sobre-extension bajista del Nasdaq medida  |
//| en unidades de volatilidad reciente".                             |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA SALIDA CORTA LA BARRA, LA ENTRADA NO PUEDE OCURRIR EN ELLA     |
//|   El bucle del fuente evalua la salida primero y hace `continue`: |
//|   en la barra que cierra no se abre otra, aunque la senal este.   |
//|                                                                  |
//| EL Z SE NORMALIZA POR sqrt(n_caida)                               |
//|   z = r_k / (sigma * sqrt(n_caida)), con r_k la diferencia de     |
//|   log-precios de n_caida barras y sigma la desviacion de los      |
//|   log-retornos de UNA barra. Sin la raiz el umbral cambia de      |
//|   escala y el filtro deja de disparar.                            |
//|                                                                  |
//| EL FILTRO DE VOLATILIDAD ES UNA MEDIANA MOVIL DE 209 SIGMAS       |
//|   `sigma_t.rolling(209).median()`. Con 209 (impar) pandas toma el |
//|   valor central; no hay promedio de dos.                          |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCaida       = 6;                    // barras de la caida
input int      InpNVol         = 40;                   // ventana de sigma
input double   InpUmbralSigma  = 1.0107369217980693;   // z que dispara
input int      InpVolLookback  = 209;                  // ventana de la mediana
input int      InpHoldMax      = 40;                   // tope de barras
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnes arnes;

bool en_posicion = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Desviacion muestral de los log-retornos de las `InpNVol` barras   |
//| que terminan en `desplaz`.                                        |
//+------------------------------------------------------------------+
bool Sigma(const int desplaz, double &salida)
  {
   int n = InpNVol;
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, n + 1, c) != n + 1)
      return(false);
   double r[];
   ArrayResize(r, n);
   double suma = 0.0;
   for(int i = 0; i < n; i++)
     {
      if(c[i] <= 0.0 || c[i + 1] <= 0.0) return(false);
      r[i] = MathLog(c[i + 1] / c[i]);
      suma += r[i];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int i = 0; i < n; i++) acum += (r[i] - media) * (r[i] - media);
   salida = MathSqrt(acum / (n - 1));
   return(true);
  }

//+------------------------------------------------------------------+
//| Mediana de los `InpVolLookback` sigmas que terminan en `desplaz`. |
//+------------------------------------------------------------------+
bool MedianaSigma(const int desplaz, double &salida)
  {
   double v[];
   ArrayResize(v, InpVolLookback);
   for(int k = 0; k < InpVolLookback; k++)
      if(!Sigma(desplaz + k, v[k])) return(false);
   ArraySort(v);
   int n = InpVolLookback;
   salida = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
   return(true);
  }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double cierre_k = iClose(_Symbol, _Period, 1 + InpNCaida);
   if(cierre <= 0.0 || cierre_k <= 0.0)
      return;

   double sigma, mediana, sma;
   bool hay_sigma   = Sigma(1, sigma) && sigma > 0.0;
   bool hay_mediana = MedianaSigma(1, mediana);
   bool hay_sma     = MediaCierres(1, InpNCaida, sma);

   double z = 0.0;
   if(hay_sigma)
      z = (MathLog(cierre) - MathLog(cierre_k)) / (sigma * MathSqrt((double)InpNCaida));

   bool entrada_cruda = hay_sigma && hay_mediana
                        && z < -InpUmbralSigma
                        && sigma > mediana;

   // La entrada que se REPORTA es la mascara cruda, no la del seguimiento.
   // El fuente devuelve "entries" sin filtrar por posicion, asi que una barra
   // puede llevar entrada y salida a la vez, y el motor descarta las dos.
   // Reportar solo la que abre posicion hace que ese conflicto no exista, y
   // entonces se cierra donde el motor mantiene abierto: 82% de salidas.
   bool entrada = entrada_cruda;
   bool salida  = false;

   // "en_posicion" sigue la construccion de la mascara de SALIDAS, que en el
   // fuente es un recorrido aparte. La salida va primero y corta la barra.
   if(en_posicion)
     {
      barras_dentro++;
      bool recupero = hay_sma && cierre > sma;
      if(recupero || barras_dentro >= InpHoldMax)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
        }
     }
   if(!en_posicion && !salida && entrada_cruda)
     {
      en_posicion = true;
      barras_dentro = 0;
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
