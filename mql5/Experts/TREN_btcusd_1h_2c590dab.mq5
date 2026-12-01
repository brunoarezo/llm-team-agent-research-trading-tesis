//+------------------------------------------------------------------+
//| TREN_btcusd_1h_2c590dab.mq5                                      |
//| Ruptura de canal de Donchian (sobre cierres) con filtro de        |
//| tendencia en btcusd. Sale por canal de salida mas chico o por      |
//| plazo maximo desde la ultima señal cruda de entrada.               |
//|                                                                   |
//| LOS CANALES SON SOBRE CIERRES DESPLAZADOS, SIN LA BARRA ACTUAL     |
//|   `close.shift(1).rolling(n).max()/.min()`: ventana de n cierres   |
//|   que termina en la barra ANTERIOR a la que decide (desp+1).       |
//|                                                                   |
//| EL PLAZO CUENTA DESDE LA ULTIMA ENTRADA CRUDA, NO DESDE LA REAL    |
//|   `bars_since_entry` usa `entries` (ruptura & tendencia, SIN        |
//|   enmascarar por salida) para fijar `last_entry`: una ruptura que  |
//|   luego quedo anulada por "entries & ~exits" sigue reiniciando el  |
//|   contador de plazo igual. El port lleva un contador global propio |
//|   (no ligado a si el arnes abrio) y recalcula `entrada final =      |
//|   entrada_cruda & !salida` al final, como el fuente.                |
//|                                                                   |
//| SIN NECESIDAD DE ESTADO "EN POSICION": el arnes ya ignora un        |
//|   AbrirLargo() si ya esta abierto, igual que vectorbt ignoraria una |
//|   entrada repetida; por eso entrada_cruda puede dispararse en       |
//|   varias barras seguidas sin romper nada.                          |
//|                                                                   |
//| EL CONTADOR DE PLAZO SE CALIENTA CON LA HISTORIA PREVIA            |
//|   Calentar() repasa EvaluarBarra sobre [InpDesde, barra 1).        |
//|                                                                   |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md) — por    |
//| construccion, ya que `entrada final = entrada_cruda & !salida`.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN  = 162;   // donchian_n
input int      InpTendenciaN = 59;    // tendencia_n
input int      InpSalidaN    = 37;    // salida_n
input int      InpHoldMax    = 380;   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

long g_contador        = 0;
long g_bar_entrada     = -2000000000;
bool g_calentado       = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo/minimo de `n` cierres que terminan en `desp` (el mas
//--- reciente de la ventana).
bool ExtremoCierres(const int desp, const int n, const bool mayor, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double v = c[0];
   for(int k = 1; k < n; k++)
      if(mayor ? (c[k] > v) : (c[k] < v)) v = c[k];
   salida = v;
   return(true);
  }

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

void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   g_contador++;
   entrada = false;
   salida  = false;

   double cl = iClose(_Symbol, _Period, desp);
   if(cl <= 0.0) return;

   double dh = 0.0, sma_t = 0.0, dl_exit = 0.0;
   bool hay_dh    = ExtremoCierres(desp + 1, InpDonchianN, true,  dh);
   bool hay_sma   = Media(desp, InpTendenciaN, sma_t);
   bool hay_dlexit = ExtremoCierres(desp + 1, InpSalidaN, false, dl_exit);

   bool entrada_cruda = hay_dh && hay_sma && (cl > dh) && (cl > sma_t);
   if(entrada_cruda)
      g_bar_entrada = g_contador;

   bool time_stop = (g_bar_entrada > -1000000000) &&
                    ((g_contador - g_bar_entrada) >= (long)InpHoldMax);
   bool exit_channel = hay_dlexit && (cl < dl_exit);

   salida  = exit_channel || time_stop;
   entrada = entrada_cruda && !salida;
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
      repasadas++;
     }
   Print("TREN_btcusd_2c590dab: calentamiento sobre ", repasadas, " barras previas");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_calentado)
     {
      Calentar();
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

   //--- Conflicto: 0 barras segun el .md (entrada ya descuenta salida).
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
