//+------------------------------------------------------------------+
//| OVER_ndx_1h_46922566.mq5                                         |
//| Prima overnight del Nasdaq: compra en la barra de hora_cierre si |
//| el dia va tranquilo (rango acumulado por debajo de atr_mult      |
//| veces la media de rangos diarios previos) y el cierre esta por   |
//| encima de la media de cierres diarios previos; suelta en la      |
//| primera barra de hora_apertura, con tope de 30 barras.           |
//|                                                                  |
//| LOS DOS ESTADISTICOS DIARIOS SOLO MIRAN DIAS ANTERIORES          |
//|   daily_range.rolling(atr_n).mean().shift(1) y                   |
//|   daily_close.rolling(ma_n).mean().shift(1), mapeados de vuelta  |
//|   a cada barra por su dia. El port lleva dos anillos (rangos y   |
//|   cierres diarios) que se empujan al cerrar cada dia y fija los  |
//|   dos valores del dia nuevo en su primera barra.                 |
//|                                                                  |
//| EL RANGO DEL DIA ES ACUMULADO                                    |
//|   cummax/cummin dentro del dia natural: en la barra de           |
//|   hora_cierre solo entran las barras ya vistas de ese dia.       |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS; LAS SALIDAS SALEN DE UN BUCLE           |
//|   entries_raw se devuelve tal cual (1.243 entradas para 1.243    |
//|   operaciones), pero el bucle de salidas lleva su propio         |
//|   in_position y bars_since_entry: una entrada que llega estando  |
//|   dentro NO reinicia el contador. El port replica esas dos       |
//|   variables en vez de preguntarle al arnes.                      |
//|                                                                  |
//| EL TOPE DE 30 BARRAS ES CONSTANTE, NO UN PARAMETRO               |
//|   hold_max_bars = 30 en el fuente; no se declara como input.     |
//|                                                                  |
//| CALENTAMIENTO: los anillos diarios son estado propio y el tester |
//|   no dispara OnTick sobre las ~100 barras que adelanta; sin      |
//|   repasarlas los 34 dias del ATR se completarian tarde y se      |
//|   perderian entradas. Calentar() repasa la historia previa,      |
//|   acotada a InpDesde, sin operar.                                |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraCierre   = 20;                 // hora_cierre
input int      InpHoraApertura = 14;                 // hora_apertura
input int      InpAtrN         = 34;                 // atr_n
input double   InpAtrMult      = 1.3707895935438146; // atr_mult
input int      InpMaN          = 27;                 // ma_n
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

#define TOPE_BARRAS 30

CTesisArnes arnes;

long   g_dia     = 0;
bool   g_hay_dia = false;
double g_dh = 0.0, g_dl = 0.0, g_dc = 0.0;

double g_rangos[];  int g_nrg = 0, g_crg = 0;
double g_cierres[]; int g_ncl = 0, g_ccl = 0;

double g_atr_dia = TESIS_VACIO;
double g_ma_dia  = TESIS_VACIO;

bool   g_dentro = false;
int    g_desde  = 0;
bool   g_caliente = false;

int OnInit()
  {
   ArrayResize(g_rangos,  MathMax(InpAtrN, 1));
   ArrayResize(g_cierres, MathMax(InpMaN, 1));
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

void EmpujarRango(const double v)
  {
   g_rangos[g_crg] = v;
   g_crg = (g_crg + 1) % InpAtrN;
   if(g_nrg < InpAtrN) g_nrg++;
  }

void EmpujarCierre(const double v)
  {
   g_cierres[g_ccl] = v;
   g_ccl = (g_ccl + 1) % InpMaN;
   if(g_ncl < InpMaN) g_ncl++;
  }

double MediaAnillo(const double &ring[], const int n, const int llenos)
  {
   if(llenos < n) return(TESIS_VACIO);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += ring[k];
   return(s / n);
  }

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

   long dia = (long)t / 86400;

   if(!g_hay_dia || dia != g_dia)
     {
      if(g_hay_dia)
        {
         EmpujarRango(g_dh - g_dl);
         EmpujarCierre(g_dc);
        }
      //--- shift(1) diario: los dos estadisticos del dia nuevo salen de
      //--- dias estrictamente anteriores.
      g_atr_dia = MediaAnillo(g_rangos,  InpAtrN, g_nrg);
      g_ma_dia  = MediaAnillo(g_cierres, InpMaN,  g_ncl);

      g_dia     = dia;
      g_hay_dia = true;
      g_dh = alto;
      g_dl = bajo;
     }
   else
     {
      if(alto > g_dh) g_dh = alto;
      if(bajo < g_dl) g_dl = bajo;
     }
   g_dc = cierre;

   MqlDateTime st;
   TimeToStruct(t, st);

   double rango_hasta_ahora = g_dh - g_dl;
   bool calma     = !EsVacio(g_atr_dia) && (rango_hasta_ahora < InpAtrMult * g_atr_dia);
   bool tendencia = !EsVacio(g_ma_dia)  && (cierre > g_ma_dia);

   entrada = (st.hour == InpHoraCierre) && calma && tendencia;

   //--- Bucle de salidas del fuente: primero cierra, despues abre.
   if(g_dentro)
     {
      g_desde++;
      if(st.hour == InpHoraApertura || g_desde >= TOPE_BARRAS)
        {
         salida   = true;
         g_dentro = false;
        }
     }
   if(entrada && !g_dentro)
     {
      g_dentro = true;
      g_desde  = 0;
     }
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
