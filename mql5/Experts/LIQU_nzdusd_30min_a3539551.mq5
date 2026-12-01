//+------------------------------------------------------------------+
//| LIQU_nzdusd_30min_a3539551.mq5                                   |
//| Prima de iliquidez de la madrugada europea en nzdusd: compra la  |
//| desviacion extrema bajo la banda inferior, con rango brusco, en  |
//| la ventana horaria de libro fino; sale al cruzar la media o a    |
//| las hold_max barras.                                             |
//|                                                                  |
//| NO USA VOLUMEN                                                   |
//|   Pese a la familia, el fuente no lee `volume`: la iliquidez la  |
//|   define la hora. Ventana [hora_inicio, hora_inicio +            |
//|   ancho_ventana) en la hora de la marca de tiempo de la barra    |
//|   (la de apertura): con 0 y 2, las barras 00:00, 00:30, 01:00 y  |
//|   01:30.                                                         |
//|                                                                  |
//| LA BANDA Y LA MEDIANA INCLUYEN LA BARRA QUE DECIDE               |
//|   media y std (MUESTRAL, ddof=1) de los ventana_banda cierres     |
//|   que terminan en la barra 1; mediana del rango H-L de las       |
//|   mismas barras (ventana impar: el elemento central). El rango  |
//|   tiene que superar 1,5 veces esa mediana (factor fijo, no es un |
//|   parametro).                                                    |
//|                                                                  |
//| LA SALIDA POR MEDIA NO EXIGE ESTAR EN LA VENTANA HORARIA.        |
//| MAQUINA DE ESTADOS if/else: 0 conflictos medidos en Python.      |
//| Estado propio (posicion, barras): Calentar() desde InpDesde.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraInicio   = 0;                  // hora_inicio
input int      InpAnchoVentana = 2;                  // ancho_ventana
input int      InpVentanaBanda = 25;                 // ventana_banda
input double   InpNDesv        = 1.01298681830581;   // n_desv
input int      InpHoldMax      = 5;                  // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_posicion = false;
int  g_barras      = 0;
bool g_caliente    = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media, desviacion muestral de los cierres y mediana del rango de
//--- las `n` barras que terminan en `desp` (incluida).
bool Banda(const int desp, const int n, double &media, double &desv, double &mediana)
  {
   double h[], l[], c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   if(CopyHigh(_Symbol,  _Period, desp, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desp, n, l) != n) return(false);
   if(n < 2) return(false);

   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += c[k];
   media = suma / n;
   double sq = 0.0;
   for(int k = 0; k < n; k++) { double d = c[k] - media; sq += d * d; }
   desv = MathSqrt(sq / (n - 1));

   double r[];
   ArrayResize(r, n);
   for(int k = 0; k < n; k++) r[k] = h[k] - l[k];
   ArraySort(r);
   int m = n / 2;
   mediana = (n % 2 == 1) ? r[m] : 0.5 * (r[m - 1] + r[m]);
   return(true);
  }

bool EnVentanaHoraria(const datetime t)
  {
   int hora = (int)((t % 86400) / 3600);
   int fin = (InpHoraInicio + InpAnchoVentana) % 24;
   if(fin > InpHoraInicio)
      return(hora >= InpHoraInicio && hora < fin);
   return(hora >= InpHoraInicio || hora < fin);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t1 = iTime(_Symbol, _Period, desp);
   double c1 = iClose(_Symbol, _Period, desp);
   double h1 = iHigh(_Symbol, _Period, desp);
   double l1 = iLow(_Symbol,  _Period, desp);
   if(t1 == 0 || c1 <= 0.0) return(false);

   double media = 0.0, desv = 0.0, mediana = 0.0;
   bool hay_banda = Banda(desp, InpVentanaBanda, media, desv, mediana);

   if(!g_en_posicion)
     {
      if(hay_banda && EnVentanaHoraria(t1)
         && c1 < media - InpNDesv * desv
         && (h1 - l1) > mediana * 1.5)
        {
         entrada = true;
         g_en_posicion = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      bool cruce_media = hay_banda && (c1 > media);
      if(cruce_media || g_barras >= InpHoldMax)
        {
         salida = true;
         g_en_posicion = false;
         g_barras = 0;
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
   Print("LIQU_a3539551: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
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

   //--- Conflicto: 0 barras medidas en Python. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
