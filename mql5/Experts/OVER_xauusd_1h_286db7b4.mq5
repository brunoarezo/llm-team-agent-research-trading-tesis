//+------------------------------------------------------------------+
//| OVER_xauusd_1h_286db7b4.mq5                                      |
//| Prima overnight del oro: compra al cierre americano si la        |
//| actividad reciente supera la habitual a esa hora y el precio no  |
//| esta en el extremo alto de su rango; suelta en la reapertura     |
//| asiatica o al agotarse el plazo desde la ultima senal.           |
//|                                                                  |
//| LA MEDIANA ES POR HORA DEL DIA, EXCLUYENDO LA SESION ACTUAL      |
//|   `vol_acum.groupby(hour).transform(shift(1).rolling(20,         |
//|   min_periods=10).median())`: mediana de las 20 ultimas sesiones |
//|   a la MISMA hora, sin la de hoy. Solo importa a hora_entrada,   |
//|   asi que el buffer guarda solo esa hora y se empuja DESPUES de  |
//|   decidir. Un vol_acum NaN (las 4 primeras barras de la serie)   |
//|   ocupa sitio en la ventana pero no cuenta para min_periods.     |
//|                                                                  |
//| EL BUFFER SE CALIENTA CON LA HISTORIA QUE EL TESTER NO DISPARA   |
//|   El tester adelanta el arranque para tener ~100 barras de       |
//|   historia ("start time changed to 2018.05.17 00:00 to provide  |
//|   data at beginning"): las 104 barras del 10/05 12:00 al 16/05   |
//|   23:00 quedan en la cache pero OnTick nunca corre sobre ellas.  |
//|   Un port con estado arranca con el buffer vacio y no junta las  |
//|   10 observaciones hasta el 01/06, mientras Python ya cuenta las |
//|   sesiones de las 22:00 del 10, 11, 14, 15 y 16 de mayo: se      |
//|   perdian las entradas del 24, 29, 30 y 31/05 (99,53% en vez de  |
//|   100%). Calentar() repite en la primera barra la misma logica   |
//|   sobre toda la historia previa, sin operar, para dejar el       |
//|   buffer y el contador exactamente como los tendria Python.      |
//|                                                                  |
//| EL VOLUMEN ES DE TICS                                            |
//|   `df["volume"]` del parquet se siembra como tick_volume:        |
//|   `CopyTickVolume`, como en los ports BREA_.                     |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA ULTIMA SENAL, NO DESDE LA POSICION      |
//|   `idx_entrada.ffill()`: se reinicia con cada senal de entrada,  |
//|   haya abierto o no, y `>= max_barras` sigue en verdadero hasta  |
//|   la siguiente senal (de ahi las 27.491 salidas del Python).     |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraEntrada = 22;                   // hora_entrada
input int      InpHoraSalida  = 2;                    // hora_salida
input int      InpNActividad  = 5;                    // n_actividad
input int      InpMaxBarras   = 24;                   // max_barras
input double   InpPctExtremo  = 0.13034366988246313;  // pct_extremo
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

#define VENTANA_MEDIANA 20
#define MIN_MEDIANA     10

CTesisArnes arnes;

double g_hist[VENTANA_MEDIANA];   // vol_acum de las sesiones previas a hora_entrada
int    g_nh  = 0;
int    g_cur = 0;

int    g_desde = -1;              // barras desde la ultima SENAL de entrada
bool   g_caliente = false;        // ya se repaso la historia previa al arranque

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

void Empujar(const double v)
  {
   g_hist[g_cur] = v;
   g_cur = (g_cur + 1) % VENTANA_MEDIANA;
   if(g_nh < VENTANA_MEDIANA) g_nh++;
  }

//--- Mediana de los valores NO vacios de la ventana; falso si hay menos
//--- de MIN_MEDIANA (el min_periods de pandas cuenta observaciones).
bool MedianaHist(double &salida)
  {
   double v[];
   int n = 0;
   for(int k = 0; k < g_nh; k++)
     {
      if(EsVacio(g_hist[k])) continue;
      ArrayResize(v, n + 1);
      v[n] = g_hist[k]; n++;
     }
   if(n < MIN_MEDIANA) return(false);
   ArraySort(v);
   salida = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
   return(true);
  }

bool SumaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s;
   return(true);
  }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//+------------------------------------------------------------------+
//| Toda la logica de una barra cerrada, en el desplazamiento `desp`. |
//| Actualiza el estado (buffer de la mediana y contador desde la     |
//| ultima senal) y devuelve las senales de esa barra. Se usa igual   |
//| para la barra 1 en cada tick y para el repaso de la historia.     |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, desp), t);

   double vol_acum = 0.0, hi = 0.0, lo = 0.0;
   bool hay_vol   = SumaVolumen(desp, InpNActividad, vol_acum);
   bool hay_rango = MaxAltos(desp, InpNActividad, hi) && MinBajos(desp, InpNActividad, lo);

   if(t.hour == InpHoraEntrada)
     {
      double mediana = 0.0;
      bool hay_med = MedianaHist(mediana);
      if(hay_vol && hay_med && hay_rango)
        {
         double umbral = lo + (1.0 - InpPctExtremo) * (hi - lo);
         entrada = (vol_acum > mediana) && (cierre <= umbral);
        }
      //--- shift(1) dentro del grupo horario: se empuja DESPUES de decidir.
      Empujar(hay_vol ? vol_acum : TESIS_VACIO);
     }

   //--- El ffill incluye la barra actual: una senal pone el contador a 0.
   if(entrada)
      g_desde = 0;
   else if(g_desde >= 0)
      g_desde++;
   bool forzada = (g_desde >= 0) && (g_desde >= InpMaxBarras);

   salida = (t.hour == InpHoraSalida) || forzada;
   return(true);
  }

//--- Repasa, de la mas vieja a la mas nueva, todas las barras cerradas
//--- anteriores a la barra 1: las que el tester cargo como historia pero
//--- sobre las que nunca disparo OnTick. Sin operar: solo deja el estado.
void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("OVER_286db7b4: calentamiento sobre ", repasadas, " barras previas (",
         g_nh, " sesiones a hora_entrada en el buffer)");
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

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
