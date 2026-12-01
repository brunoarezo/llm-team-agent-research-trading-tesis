//+------------------------------------------------------------------+
//| OVER_gdaxi_1h_3a593e09.mq5                                       |
//| Prima overnight del DAX: compra en la barra que cierra la sesion |
//| europea si esa sesion fue mas estrecha que lo habitual y cerro   |
//| en la mitad alta de su propio rango; suelta en la barra de       |
//| apertura de la sesion siguiente.                                 |
//|                                                                  |
//| LA SESION SE ACUMULA DESDE SU BARRA DE APERTURA                  |
//|   sesion_id es cumsum(hora == hora_apertura) y el groupby corre  |
//|   cummax/cummin SOLO sobre las barras en sesion (las de fuera    |
//|   caen en el grupo -1 y se descartan con un where). El port      |
//|   reinicia el maximo/minimo en la barra de hora_apertura y lo    |
//|   extiende con cada barra de hora_apertura..hora_cierre. Si un   |
//|   dia no tiene barra de apertura, sesion_id no cambia y sus      |
//|   barras siguen acumulando en la sesion anterior: el port hace   |
//|   lo mismo, porque solo reinicia en la barra de apertura.        |
//|                                                                  |
//| LA MEDIANA EXCLUYE LA SESION QUE DECIDE                          |
//|   rangos_cerrados.shift(1).rolling(n_sesiones,                   |
//|   min_periods=n_sesiones).median(): las n_sesiones sesiones      |
//|   CERRADAS anteriores, no barras. El anillo se empuja DESPUES de |
//|   decidir y hace falta que este lleno.                           |
//|                                                                  |
//| LA POSICION DEL CIERRE SE ARRASTRA CON ffill                     |
//|   pos_val se calcula solo en las barras de cierre y entra en la  |
//|   serie via dropna(): si el rango de la sesion fuera 0 el valor  |
//|   es NaN, no se asigna, y el ffill deja visible el de la sesion  |
//|   ANTERIOR. El port guarda ese ultimo valor valido en g_pos_ff.  |
//|                                                                  |
//| CALENTAMIENTO: el anillo de rangos y el acumulado de la sesion   |
//|   son estado propio y el tester no dispara OnTick sobre las      |
//|   ~100 barras que adelanta. Con n_sesiones 10 eso son mas        |
//|   sesiones de las que caben en el adelanto, asi que Calentar()   |
//|   repasa la historia previa (acotada a InpDesde) sin operar.     |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpRangoMult    = 0.8987782670638773; // rango_mult
input int      InpNSesiones    = 10;                 // n_sesiones
input int      InpHoraApertura = 9;                  // hora_apertura
input int      InpHoraCierre   = 17;                 // hora_cierre
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnes arnes;

double g_run_high = TESIS_VACIO;   // cummax de la sesion en curso
double g_run_low  = TESIS_VACIO;   // cummin de la sesion en curso
double g_pos_ff   = TESIS_VACIO;   // posicion_cierre con ffill

double g_ring[];                   // rangos de sesiones cerradas anteriores
int    g_nr  = 0;
int    g_cur = 0;

bool   g_caliente = false;

int OnInit()
  {
   ArrayResize(g_ring, MathMax(InpNSesiones, 1));
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

void Empujar(const double v)
  {
   g_ring[g_cur] = v;
   g_cur = (g_cur + 1) % InpNSesiones;
   if(g_nr < InpNSesiones) g_nr++;
  }

//--- Mediana de las n_sesiones sesiones del anillo. Falso si no esta lleno
//--- (min_periods = n_sesiones).
bool MedianaRing(double &salida)
  {
   if(g_nr < InpNSesiones) return(false);
   double v[];
   ArrayResize(v, InpNSesiones);
   for(int k = 0; k < InpNSesiones; k++) v[k] = g_ring[k];
   ArraySort(v);
   int n = InpNSesiones;
   salida = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
   return(true);
  }

//+------------------------------------------------------------------+
//| Avanza el estado con la barra cerrada `desp` y devuelve sus      |
//| senales. Misma funcion para el calentamiento y para OnTick.      |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0)
      return(false);
   double cierre = iClose(_Symbol, _Period, desp);
   double alto   = iHigh(_Symbol, _Period, desp);
   double bajo   = iLow(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);

   MqlDateTime st;
   TimeToStruct(t, st);
   int h = st.hour;
   bool en_sesion = (h >= InpHoraApertura && h <= InpHoraCierre);

   if(h == InpHoraApertura)
     {
      //--- sesion_id cambia: el grupo arranca de cero.
      g_run_high = alto;
      g_run_low  = bajo;
     }
   else if(en_sesion)
     {
      if(EsVacio(g_run_high))
        { g_run_high = alto; g_run_low = bajo; }
      else
        {
         if(alto > g_run_high) g_run_high = alto;
         if(bajo < g_run_low)  g_run_low  = bajo;
        }
     }

   if(h == InpHoraCierre && en_sesion && !EsVacio(g_run_high))
     {
      double rango = g_run_high - g_run_low;
      //--- pos_val entra en la serie via dropna(): con rango 0 es NaN y el
      //--- ffill deja el de la sesion anterior.
      if(rango > 0.0)
         g_pos_ff = (cierre - g_run_low) / rango;

      double mediana = 0.0;
      if(MedianaRing(mediana))
        {
         double umbral = mediana * InpRangoMult;
         entrada = (rango < umbral) && (!EsVacio(g_pos_ff)) && (g_pos_ff > 0.5);
        }
      //--- shift(1) sobre las sesiones cerradas: se empuja tras decidir.
      Empujar(rango);
     }

   salida = (h == InpHoraApertura);
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
     }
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
