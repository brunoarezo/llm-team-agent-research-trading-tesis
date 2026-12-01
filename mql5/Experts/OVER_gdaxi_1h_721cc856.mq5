//+------------------------------------------------------------------+
//| OVER_gdaxi_1h_721cc856.mq5                                       |
//| Prima overnight del DAX: compra en la barra de hora_entrada si   |
//| el cierre esta en la parte alta del rango del dia y ese rango    |
//| no supera atr_mult veces el ATR diario de los dias previos;      |
//| suelta en la barra de hora_salida.                               |
//|                                                                  |
//| EL ATR ES DIARIO Y SOLO DE DIAS YA CERRADOS                      |
//|   resample("1D") + dropna(how="all") deja solo los dias CON      |
//|   barras; el rango verdadero de cada dia usa el cierre del dia   |
//|   anterior CON barras, y el primero de la serie vale high-low    |
//|   porque max(axis=1) ignora el NaN. Despues                      |
//|   rolling(rango_atr_dias).mean().shift(1): el valor que ve una   |
//|   barra del dia D es la media de los rango_atr_dias dias         |
//|   anteriores a D. El port lo lleva en un anillo que se empuja al |
//|   cerrar cada dia, y fija el ATR del dia nuevo en su primera     |
//|   barra.                                                         |
//|                                                                  |
//| EL RANGO DEL DIA ES ACUMULADO, NO EL DEL DIA COMPLETO            |
//|   groupby(floor("D")).cummax()/cummin(): en la barra de          |
//|   hora_entrada solo entran las barras del mismo dia natural ya   |
//|   vistas. Dia natural = iTime/86400.                             |
//|                                                                  |
//| LOS CINCO FILTROS DE LA ENTRADA                                  |
//|   hora, pos_en_rango >= umbral_cierre (NaN si el rango es 0,     |
//|   por el replace(0, NaN) del denominador), rango/atr <= atr_mult |
//|   (con atr 0 seria +inf y no pasa), rango > 0 y atr no NaN.      |
//|                                                                  |
//| CALENTAMIENTO: el anillo de rangos verdaderos diarios es estado  |
//|   propio y el tester no dispara OnTick sobre las ~100 barras que |
//|   adelanta (unos seis dias de gdaxi 1h, comparables a los ocho   |
//|   que necesita el ATR). Calentar() repasa la historia previa,    |
//|   acotada a InpDesde, sin operar.                                |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpUmbralCierre  = 0.8788286361243433; // umbral_cierre
input double   InpAtrMult       = 2.078855022917755;  // atr_mult
input int      InpRangoAtrDias  = 7;                  // rango_atr_dias
input int      InpHoraEntrada   = 20;                 // hora_entrada
input int      InpHoraSalida    = 9;                  // hora_salida
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

CTesisArnes arnes;

long   g_dia      = 0;
bool   g_hay_dia  = false;
double g_dh = 0.0, g_dl = 0.0, g_dc = 0.0;   // high/low acumulados y ultimo cierre
double g_prev_close = TESIS_VACIO;           // cierre del dia anterior
double g_atr_dia    = TESIS_VACIO;           // ATR asignado al dia en curso

double g_tr[];
int    g_ntr = 0;
int    g_ctr = 0;

bool   g_caliente = false;

int OnInit()
  {
   ArrayResize(g_tr, MathMax(InpRangoAtrDias, 1));
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

void EmpujarTr(const double v)
  {
   g_tr[g_ctr] = v;
   g_ctr = (g_ctr + 1) % InpRangoAtrDias;
   if(g_ntr < InpRangoAtrDias) g_ntr++;
  }

//--- Media de los rango_atr_dias rangos verdaderos del anillo.
bool MediaTr(double &salida)
  {
   if(g_ntr < InpRangoAtrDias) return(false);
   double s = 0.0;
   for(int k = 0; k < InpRangoAtrDias; k++) s += g_tr[k];
   salida = s / InpRangoAtrDias;
   return(true);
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
         //--- Cierra el dia anterior y empuja su rango verdadero.
         double tr = g_dh - g_dl;
         if(!EsVacio(g_prev_close))
            tr = MathMax(tr, MathMax(MathAbs(g_dh - g_prev_close),
                                     MathAbs(g_dl - g_prev_close)));
         EmpujarTr(tr);
         g_prev_close = g_dc;
        }
      //--- shift(1) diario: el ATR del dia nuevo son los dias ya cerrados.
      double m = 0.0;
      g_atr_dia = MediaTr(m) ? m : TESIS_VACIO;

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

   double rango_dia = g_dh - g_dl;
   if(st.hour == InpHoraEntrada && rango_dia > 0.0 && !EsVacio(g_atr_dia))
     {
      double pos = (cierre - g_dl) / rango_dia;
      bool vol_ok = (g_atr_dia > 0.0) && ((rango_dia / g_atr_dia) <= InpAtrMult);
      entrada = (pos >= InpUmbralCierre) && vol_ok;
     }

   salida = (st.hour == InpHoraSalida);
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
