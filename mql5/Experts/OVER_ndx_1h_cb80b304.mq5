//+------------------------------------------------------------------+
//| OVER_ndx_1h_cb80b304.mq5                                         |
//| Prima overnight del Nasdaq con filtro de contraccion del rango   |
//| diario: compra la ultima barra de la sesion regular (15h) si el  |
//| rango verdadero del dia en curso es chico frente a la media de   |
//| los dias previos; suelta en la apertura regular (9h) o a las     |
//| hold_bars barras de la senal.                                    |
//|                                                                  |
//| EL RANGO EN CURSO ES EL MAX-MIN ACUMULADO DEL DIA CONTRA EL      |
//| CIERRE DE AYER                                                   |
//|   running_tr = max(rh - rl, |rh - pc|, |rl - pc|), con rh y rl   |
//|   el maximo y el minimo acumulados DENTRO del dia natural y pc   |
//|   el cierre de la ultima barra del dia anterior. No es la suma   |
//|   de TRs de OVER_ndx_1h_a2e7f961 ni el TR de la barra.           |
//|   El primer dia de la serie no tiene cierre previo: pandas hace  |
//|   el max con skipna y queda rh - rl.                             |
//|                                                                  |
//| LA REFERENCIA ES POR DIA NATURAL, TOMADA EN SU ULTIMA BARRA      |
//|   `running_tr.groupby(day).last()`: el valor en la ULTIMA barra  |
//|   del dia, sea la hora que sea, no el de las 15h. Su media de    |
//|   atr_n dias lleva shift(1) y EXCLUYE el dia en curso: el buffer |
//|   se empuja cuando cambia el dia, no a las 15h.                  |
//|                                                                  |
//| LA SALIDA POR PLAZO ES LA SENAL DE ENTRADA DESPLAZADA            |
//|   `entry_positions + hold_bars`: cada SENAL de entrada, haya     |
//|   abierto o no, produce una salida hold_bars barras despues. Va  |
//|   en un buffer circular que avanza siempre, como en              |
//|   OVER_xauusd_1h_07c6b43f.                                       |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 2 VECES                      |
//|   El motor ignora las dos; se replica con la guarda.             |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN     = 12;                   // atr_n (DIAS)
input double   InpRatioMax = 0.30647631380049767;  // ratio_max
input int      InpHoldBars = 19;                   // hold_bars
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define RTH_OPEN_HOUR 9
#define RTH_LAST_HOUR 15

CTesisArnes arnes;

datetime g_dia      = 0;
bool     g_hay_dia  = false;
double   g_rh       = 0.0;     // maximo acumulado del dia
double   g_rl       = 0.0;     // minimo acumulado del dia
double   g_pc       = 0.0;     // cierre del dia anterior
bool     g_hay_pc   = false;
double   g_tr       = 0.0;     // running_tr de la ultima barra vista

double g_finales[];            // running_tr final de los ultimos dias cerrados
int    g_nfin = 0;

bool g_cola[];                 // senales de entrada de hold_bars barras atras
int  g_pos = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   ArrayResize(g_cola, InpHoldBars);
   ArrayInitialize(g_cola, false);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

void EmpujarFinal(const double v)
  {
   if(g_nfin < InpAtrN)
     {
      ArrayResize(g_finales, g_nfin + 1);
      g_finales[g_nfin] = v; g_nfin++;
      return;
     }
   for(int k = 1; k < g_nfin; k++) g_finales[k - 1] = g_finales[k];
   g_finales[g_nfin - 1] = v;
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime hora_barra = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   double bajo   = iLow(_Symbol, _Period, 1);
   double previo = iClose(_Symbol, _Period, 2);
   if(cierre <= 0.0)
      return;

   datetime dia = hora_barra - (hora_barra % 86400);
   if(dia != g_dia)
     {
      //--- El dia anterior se cierra con su ultimo running_tr: es el
      //--- `groupby(day).last()`. Se empuja ANTES de mirar el dia nuevo,
      //--- que es lo que hace el shift(1) sobre la serie diaria.
      if(g_hay_dia)
         EmpujarFinal(g_tr);
      g_dia = dia; g_hay_dia = true;
      g_rh = alto; g_rl = bajo;
      g_hay_pc = (previo > 0.0);
      g_pc = previo;
     }
   else
     {
      if(alto > g_rh) g_rh = alto;
      if(bajo < g_rl) g_rl = bajo;
     }

   double tr = g_rh - g_rl;
   if(g_hay_pc)
      tr = MathMax(tr, MathMax(MathAbs(g_rh - g_pc), MathAbs(g_rl - g_pc)));
   g_tr = tr;

   MqlDateTime t;
   TimeToStruct(hora_barra, t);

   bool entrada = false;
   if(t.hour == RTH_LAST_HOUR && g_nfin >= InpAtrN)
     {
      double suma = 0.0;
      for(int k = 0; k < g_nfin; k++) suma += g_finales[k];
      double base = suma / InpAtrN;
      //--- base == 0 daria inf o NaN, y ninguno es < ratio_max.
      if(base > 0.0 && (tr / base) < InpRatioMax)
         entrada = true;
     }

   //--- La salida de ahora es la senal de hold_bars barras atras. La cola
   //--- avanza SIEMPRE, se opere o no.
   bool salida_plazo = g_cola[g_pos];
   g_cola[g_pos] = entrada;
   g_pos = (g_pos + 1) % InpHoldBars;

   bool salida = (t.hour == RTH_OPEN_HOUR) || salida_plazo;

   //--- Conflicto: 2 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
