//+------------------------------------------------------------------+
//| OVER_ndx_1h_c34e7cb3.mq5                                         |
//| Sobrenoche del Nasdaq con filtro de cierre firme: compra la      |
//| ultima barra de la sesion si cerro en la parte alta de su rango  |
//| y la sesion no vino muy en contra.                               |
//|                                                                  |
//| `day_open` ES EL *OPEN*, NO EL CIERRE                            |
//|   `df["open"].where(is_open_bar).groupby(dia).ffill()`: la       |
//|   apertura de la barra de apertura, arrastrada DENTRO del dia y  |
//|   reiniciada cada dia. Usar el cierre de esa barra —el error     |
//|   natural, porque todo lo demas usa cierres— cambia el retorno   |
//|   de sesion en cada barra y con el el filtro.                    |
//|                                                                  |
//|   Al reiniciarse por dia, las barras anteriores a la apertura    |
//|   del contado no tienen referencia y no pueden entrar.           |
//|                                                                  |
//| EL PISO DEL RETORNO ES `> -ret_floor`, CON EL SIGNO CAMBIADO     |
//|   Con `ret_floor = 0,048` la condicion es `retorno > -0,048`:    |
//|   tolera caidas de hasta el 4,8%. Leerlo como `> ret_floor`      |
//|   exigiria una subida del 4,8% y casi no dispararia nunca.       |
//|                                                                  |
//| UN RANGO NULO DA POSICION 0,5, NO CERO NI NaN                    |
//|   `np.where(rng > 0, ..., 0.5)`. Con 0,5 la barra no supera el   |
//|   umbral de 0,74 y no entra, pero tampoco invalida nada.         |
//|                                                                  |
//| EL PLAZO SE CUENTA ANTES DE COMPROBARLO: la barra siguiente a la |
//| entrada vale 1.                                                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCloseHour = 18;                   // close_hour
input int      InpOpenHour  = 15;                   // open_hour
input double   InpClosePos  = 0.7432910709040437;   // close_pos
input double   InpRetFloor  = 0.04794715619491631;  // ret_floor
input int      InpMaxBars   = 27;                   // max_bars
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

datetime g_dia = 0;
double   g_apertura = 0.0;
bool     g_hay_apertura = false;

bool dentro = false;
int  desde  = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime hora_barra = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   double abre   = iOpen(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   //--- La referencia se reinicia cada dia natural.
   datetime dia = hora_barra - (hora_barra % 86400);
   if(dia != g_dia)
     { g_dia = dia; g_hay_apertura = false; g_apertura = 0.0; }

   MqlDateTime t;
   TimeToStruct(hora_barra, t);
   if(t.hour == InpOpenHour)
     { g_apertura = abre; g_hay_apertura = true; }

   double rango = alto - bajo;
   double posicion = (rango > 0.0) ? (cierre - bajo) / rango : 0.5;

   bool crudo = false;
   if(t.hour == InpCloseHour && g_hay_apertura && g_apertura > 0.0)
     {
      double retorno = (cierre - g_apertura) / g_apertura;
      //--- Piso, no techo: tolera caidas de hasta ret_floor.
      crudo = (posicion > InpClosePos) && (retorno > -InpRetFloor);
     }

   bool salida = false;
   if(dentro)
     {
      desde++;
      if(t.hour == InpOpenHour || desde >= InpMaxBars)
        { salida = true; dentro = false; desde = 0; }
     }
   if(!dentro && crudo)
     { dentro = true; desde = 0; }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && crudo)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
