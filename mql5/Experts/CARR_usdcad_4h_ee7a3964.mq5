//+------------------------------------------------------------------+
//| CARR_usdcad_4h_ee7a3964.mq5                                      |
//| Carry de financiacion usdcad: compra del retroceso contra una    |
//| banda inferior de desviacion sobre la media corta, dentro de la  |
//| deriva alcista de la media larga.                                |
//|                                                                  |
//| LAS ENTRADAS Y SALIDAS YA SALEN FILTRADAS POR ESTADO             |
//|   El fuente construye `entries`/`exits` DENTRO del bucle (no son |
//|   mascaras vectorizadas): solo marca entrada si `en_posicion` es |
//|   falso, y solo marca salida si es verdadero. El port replica la |
//|   misma maquina de estados (g_en_posicion/g_bars), no una mascara|
//|   cruda, para que la salida real sea la misma.                   |
//|                                                                  |
//| LA DESVIACION ES EL DESVIO ESTANDAR MUESTRAL (ddof=1) DE LOS      |
//| RETORNOS DE LA MEDIA CORTA, no del precio                        |
//|   `media_corta.pct_change().rolling(dev_ventana).std()`. Se      |
//|   recalculan dev_ventana+1 medias corta para armar esos retornos.|
//|                                                                  |
//| ESTADO PROPIO: HACE FALTA Calentar()                             |
//|   g_en_posicion/g_bars dependen de toda la historia desde        |
//|   InpDesde, igual que el bucle de Python arranca en la fila 0.   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaLargo    = 205;                 // ma_largo
input int      InpMaCorto    = 30;                  // ma_corto
input double   InpBandaK     = 2.562040136021737;   // banda_k
input int      InpDevVentana = 50;                  // dev_ventana
input int      InpHoldMax    = 6;                   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_posicion = false;
int  g_bars = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Desviacion estandar muestral (ddof=1) de los `ventana` retornos
//--- de la media corta que terminan en `desp`. Necesita ventana+1
//--- valores de la media corta.
bool DesviacionRetMediaCorta(const int desp, const int ma_corto, const int ventana, double &salida)
  {
   int total = ventana + 1;
   double medias[];
   ArrayResize(medias, total);
   for(int k = 0; k < total; k++)
     {
      double m;
      if(!Media(desp + k, ma_corto, m)) return(false);
      medias[k] = m;
     }
   double rets[];
   ArrayResize(rets, ventana);
   for(int k = 0; k < ventana; k++)
     {
      if(medias[k + 1] == 0.0) return(false);
      rets[k] = medias[k] / medias[k + 1] - 1.0;
     }
   double suma = 0.0;
   for(int k = 0; k < ventana; k++) suma += rets[k];
   double media = suma / ventana;
   double sq = 0.0;
   for(int k = 0; k < ventana; k++) { double d = rets[k] - media; sq += d * d; }
   if(ventana <= 1) return(false);
   salida = MathSqrt(sq / (ventana - 1));
   return(true);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double media_larga = 0.0, media_corta = 0.0, desviacion = 0.0;
   bool hay_larga = Media(desp, InpMaLargo, media_larga);
   bool hay_corta = Media(desp, InpMaCorto, media_corta);
   bool hay_dev   = DesviacionRetMediaCorta(desp, InpMaCorto, InpDevVentana, desviacion);

   bool deriva_positiva = hay_larga && (c1 > media_larga);

   bool retroceso = false;
   if(hay_corta && hay_dev)
     {
      double banda_inferior = media_corta - InpBandaK * desviacion * media_corta;
      retroceso = (c1 < banda_inferior);
     }

   bool cond_entrada = deriva_positiva && retroceso;
   bool cond_salida_media = hay_corta && (c1 > media_corta);

   if(!g_en_posicion)
     {
      if(cond_entrada)
        {
         entrada = true;
         g_en_posicion = true;
         g_bars = 0;
        }
     }
   else
     {
      g_bars++;
      if(cond_salida_media || g_bars >= InpHoldMax)
        {
         salida = true;
         g_en_posicion = false;
         g_bars = 0;
        }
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
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("CARR_ee7a3964: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
         g_en_posicion, ")");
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
   if(!Procesar(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
