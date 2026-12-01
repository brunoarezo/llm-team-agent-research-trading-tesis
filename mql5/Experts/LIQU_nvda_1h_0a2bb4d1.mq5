//+------------------------------------------------------------------+
//| LIQU_nvda_1h_0a2bb4d1.mq5                                        |
//| Prima de inventario del creador de mercado en NVDA: compra en la |
//| apertura de una sesion nueva cuando la ULTIMA barra de la sesion |
//| anterior cerro debil, suelta al recuperar ese cierre, al romper |
//| un stop bajo el minimo previo, o a las hold_max aperturas de     |
//| sesion.                                                          |
//|                                                                  |
//| TODO SE EVALUA SOLO EN LA PRIMERA BARRA DE CADA SESION           |
//|   `is_first_of_session` compara la fecha de la barra actual con  |
//|   la de la anterior (no hay huecos: la barra previa a la primera |
//|   de un dia nuevo es, por construccion del dataset horario, la   |
//|   ULTIMA barra observada del dia anterior). Fuera de esa barra   |
//|   el fuente no hace nada (`pass`): ni entra, ni sale, ni cuenta   |
//|   barras_held.                                                    |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 17 VECES SEGUN EL .md        |
//|   El cierre y la posible reapertura se evaluan con dos `if`      |
//|   SUELTOS dentro del mismo bloque "primera barra de la sesion":  |
//|   si la posicion se cierra ahi, el mismo paso puede reabrirla si |
//|   la senal debil de la sesion anterior tambien esta activa. El   |
//|   port replica los dos `if` sin encadenar.                       |
//|                                                                  |
//| LA SENAL DEBIL Y EL ATR SE LEEN DE LA ULTIMA BARRA DE LA SESION   |
//| ANTERIOR (desp+1), NO de la barra que decide (desp)               |
//|   close_pos, ret, ret_std son de esa barra previa, SIN desplazar  |
//|   dentro de si mismos (usan su propia historia hacia atras).      |
//|                                                                  |
//| LA DESVIACION DE `ret` ES MUESTRAL (ddof=1), COMO pandas .std()  |
//|                                                                  |
//| ESTADO PROPIO (posicion, precio de referencia, stop, barras      |
//| mantenidas): HACE FALTA Calentar() sobre la historia desde       |
//| InpDesde.                                                         |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpCloseFrac = 0.3003605478118496;   // close_frac
input double   InpKShock    = 0.8857377714976723;   // k_shock
input int      InpVolLen    = 12;                   // vol_len
input int      InpHoldMax   = 4;                    // hold_max
input int      InpAtrLen    = 20;                   // atr_len
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_posicion = false;
double g_entry_price_ref = 0.0;
double g_stop_level = TESIS_VACIO;
int    g_bars_held = 0;
bool   g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimpleAt(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

//--- Desviacion estandar muestral (ddof=1) de los `n` retornos simples
//--- de cierre que terminan en `desp`.
bool RetStdAt(const int desp, const int n, double &out)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double rets[];
   ArrayResize(rets, n);
   for(int k = 0; k < n; k++)
     {
      if(c[k + 1] == 0.0) return(false);
      rets[k] = c[k] / c[k + 1] - 1.0;
     }
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += rets[k];
   double media = suma / n;
   double sq = 0.0;
   for(int k = 0; k < n; k++) { double d = rets[k] - media; sq += d * d; }
   if(n <= 1) return(false);
   out = MathSqrt(sq / (n - 1));
   return(true);
  }

//--- weak_signal_raw en `desp`: posicion del cierre en el rango propio
//--- por debajo de close_frac Y retorno mas negativo que k_shock*std.
bool WeakSignalAt(const int desp, bool &weak)
  {
   weak = false;
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol,  _Period, desp);
   double c = iClose(_Symbol, _Period, desp);
   double cprev = iClose(_Symbol, _Period, desp + 1);
   if(h <= 0.0 || l <= 0.0 || c <= 0.0 || cprev <= 0.0) return(false);

   double rng = h - l;
   if(rng <= 0.0) return(true);   // close_pos NaN: weak queda en false

   double close_pos = (c - l) / rng;
   double ret = c / cprev - 1.0;

   double ret_std;
   if(!RetStdAt(desp, InpVolLen, ret_std)) return(true);   // ret_std NaN: weak false

   weak = (close_pos < InpCloseFrac) && (ret < -InpKShock * ret_std);
   return(true);
  }

bool EsPrimeraBarraDeSesion(const int desp)
  {
   datetime t1 = iTime(_Symbol, _Period, desp);
   datetime t2 = iTime(_Symbol, _Period, desp + 1);
   if(t1 == 0 || t2 == 0) return(false);
   MqlDateTime s1, s2;
   TimeToStruct(t1, s1);
   TimeToStruct(t2, s2);
   return(!(s1.year == s2.year && s1.mon == s2.mon && s1.day == s2.day));
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t1 = iTime(_Symbol, _Period, desp);
   datetime t2 = iTime(_Symbol, _Period, desp + 1);
   if(t1 == 0 || t2 == 0) return(false);

   if(!EsPrimeraBarraDeSesion(desp))
      return(true);        // fuera de la primera barra de sesion: nada que hacer

   int prev = desp + 1;
   bool weak_prev;
   if(!WeakSignalAt(prev, weak_prev)) weak_prev = false;

   double close_now  = iClose(_Symbol, _Period, desp);
   double low_prev    = iLow(_Symbol,  _Period, prev);
   double close_prev  = iClose(_Symbol, _Period, prev);
   if(close_now <= 0.0) return(false);

   //--- Dos `if` sueltos, NO un if/elif: ver la cabecera.
   if(g_en_posicion)
     {
      g_bars_held++;
      if(close_now >= g_entry_price_ref)
        {
         salida = true;
         g_en_posicion = false;
        }
      else if(!EsVacio(g_stop_level) && close_now < g_stop_level)
        {
         salida = true;
         g_en_posicion = false;
        }
      else if(g_bars_held >= InpHoldMax)
        {
         salida = true;
         g_en_posicion = false;
        }
     }

   double atr_prev;
   bool hay_atr_prev = AtrSimpleAt(prev, InpAtrLen, atr_prev);

   if(!g_en_posicion && weak_prev && hay_atr_prev)
     {
      entrada = true;
      g_en_posicion = true;
      g_entry_price_ref = close_prev;
      g_stop_level = low_prev - 0.5 * atr_prev;
      g_bars_held = 0;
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
   Print("LIQU_0a2bb4d1: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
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

   //--- Conflicto: 17 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
