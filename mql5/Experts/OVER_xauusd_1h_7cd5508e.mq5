//+------------------------------------------------------------------+
//| OVER_xauusd_1h_7cd5508e.mq5                                      |
//| Prima overnight del oro: compra al cierre de Nueva York de lunes |
//| a viernes salvo que la sesion diurna haya caido mas de           |
//| umbral_caida desviaciones, y vende en la apertura de Londres.    |
//|                                                                  |
//| EL RETORNO DE SESION ES ENTRE DOS CIERRES DEL MISMO DIA NATURAL  |
//|   `log(close[hora_entrada] / close[hora_salida])` con las dos    |
//|   barras en la MISMA fecha (reindex por fecha). Como hora_salida |
//|   (11) es anterior a hora_entrada (22), el cierre de salida ya   |
//|   existe cuando se decide. Si ese dia no tuvo barra de las 11,   |
//|   el retorno es NaN, la entrada se apaga y el NaN ocupa sitio en |
//|   la ventana de volatilidad.                                     |
//|                                                                  |
//| LA VOLATILIDAD ES DE SESIONES, NO DE BARRAS, Y EXCLUYE LA DE HOY |
//|   `session_ret.rolling(ventana_vol, min_periods=ventana_vol)     |
//|   .std().shift(1)`: desviacion muestral (ddof=1) de los          |
//|   ventana_vol retornos de sesion ANTERIORES (los de las ultimas  |
//|   fechas con barra de las 22, no barras). Con min_periods igual  |
//|   a la ventana, un solo NaN entre ellos la anula.                |
//|                                                                  |
//| EL FILTRO ES `zscore >= -umbral` CON fillna(False)               |
//|   Sin volatilidad todavia no se entra. Con vol 0 pandas daria    |
//|   inf (pasa si el retorno es positivo) o NaN (no pasa).          |
//|                                                                  |
//| DE LUNES A VIERNES: `dayofweek <= 4` es [1, 5] en MqlDateTime.   |
//| El buffer de retornos se alimenta TODOS los dias con barra de    |
//| las 22, tambien fin de semana: el filtro de dia solo afecta a la |
//| entrada.                                                         |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   Este port acumula estado (el anillo de retornos) en vez de     |
//|   recalcular por barra con CopyClose como los demas. El tester   |
//|   adelanta el arranque para tener historia (en la etapa 1 de     |
//|   xauusd 1h: "start time changed to 2018.05.17 00:00") y esas    |
//|   barras nunca pasan por OnTick. Sin calentamiento el anillo     |
//|   empezaba en la sesion del 17/5 y la primera entrada posible    |
//|   era la del 14/6; Python, cuya ventana para el 8/6 va del 11/5  |
//|   al 7/6, entraba el 8, 11, 12 y 13 de junio de 2018: 4          |
//|   operaciones huerfanas (99,79%). En la primera barra que ve     |
//|   OnTick, Calentar() pasa por Alimentar() las barras cerradas de |
//|   la historia en [InpDesde, barra 1), sin operar. Se acota a     |
//|   InpDesde para que en la etapa 2, donde el broker tiene         |
//|   historia de sobra, la serie empiece donde empieza la de Python.|
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraEntrada = 22;                  // hora_entrada
input int      InpHoraSalida  = 11;                  // hora_salida
input double   InpUmbralCaida = 3.7971153889410263;  // umbral_caida
input int      InpVentanaVol  = 19;                  // ventana_vol (SESIONES)
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

datetime g_dia           = 0;
double   g_cierre_salida = 0.0;    // cierre de la barra de hora_salida de hoy
bool     g_hay_salida    = false;

double g_ret[];                    // retornos de sesion anteriores (con vacios)
int    g_nr  = 0;
int    g_cur = 0;

bool   g_calentado = false;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   ArrayResize(g_ret, InpVentanaVol);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

void Empujar(const double v)
  {
   g_ret[g_cur] = v;
   g_cur = (g_cur + 1) % InpVentanaVol;
   if(g_nr < InpVentanaVol) g_nr++;
  }

//--- Desviacion muestral de las ventana_vol sesiones anteriores. Falso
//--- si faltan sesiones o alguna es NaN (min_periods = ventana).
bool DesviacionHist(double &salida)
  {
   if(g_nr < InpVentanaVol) return(false);
   double suma = 0.0;
   for(int k = 0; k < g_nr; k++)
     {
      if(EsVacio(g_ret[k])) return(false);
      suma += g_ret[k];
     }
   double media = suma / g_nr;
   double acum = 0.0;
   for(int k = 0; k < g_nr; k++)
      acum += (g_ret[k] - media) * (g_ret[k] - media);
   salida = MathSqrt(acum / (g_nr - 1));
   return(true);
  }

//--- Avanza el estado con UNA barra cerrada y devuelve sus senales. Es la
//--- misma funcion para la historia (calentamiento) y para OnTick.
void Alimentar(const datetime hora_barra, const double cierre,
               bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   MqlDateTime t;
   TimeToStruct(hora_barra, t);

   datetime dia = hora_barra - (hora_barra % 86400);
   if(dia != g_dia)
     { g_dia = dia; g_hay_salida = false; g_cierre_salida = 0.0; }

   //--- keep="first": la primera barra de hora_salida del dia.
   if(t.hour == InpHoraSalida && !g_hay_salida)
     { g_cierre_salida = cierre; g_hay_salida = true; }

   if(t.hour == InpHoraEntrada)
     {
      double ret = TESIS_VACIO;
      if(g_hay_salida && g_cierre_salida > 0.0)
         ret = MathLog(cierre / g_cierre_salida);

      double vol = 0.0;
      bool hay_vol = DesviacionHist(vol);

      bool filtro = false;
      if(!EsVacio(ret) && hay_vol)
        {
         if(vol > 0.0)
            filtro = (ret / vol) >= -InpUmbralCaida;
         else
            filtro = (ret > 0.0);      // +inf pasa; -inf y 0/0 (NaN) no
        }

      bool laborable = (t.day_of_week >= 1 && t.day_of_week <= 5);
      entrada = laborable && filtro;

      //--- shift(1): la sesion de hoy entra en la ventana DESPUES de decidir.
      Empujar(ret);
     }

   salida = (t.hour == InpHoraSalida);
  }

//--- Las barras cerradas de la historia en [InpDesde, hasta_excl), en orden
//--- cronologico, solo para formar el estado: aqui no se opera.
void Calentar(const datetime hasta_excl)
  {
   MqlRates r[];
   int n = CopyRates(_Symbol, _Period, InpDesde, hasta_excl - 1, r);
   for(int i = 0; i < n; i++)
     {
      if(r[i].time < InpDesde || r[i].time >= hasta_excl || r[i].close <= 0.0)
         continue;
      bool e = false, s = false;
      Alimentar(r[i].time, r[i].close, e, s);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime hora_barra = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   if(!g_calentado)
     {
      Calentar(hora_barra);
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   Alimentar(hora_barra, cierre, entrada, salida);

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
