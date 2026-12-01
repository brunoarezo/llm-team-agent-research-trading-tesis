//+------------------------------------------------------------------+
//| OVER_ndx_1h_a2e7f961.mq5                                         |
//| Sobrenoche del Nasdaq con filtro de calma: compra el cierre de   |
//| la sesion de contado si el dia fue tranquilo y la tendencia      |
//| acompana.                                                        |
//|                                                                  |
//| EL RANGO ES UN ACUMULADO DEL TR DENTRO DEL DIA                   |
//|   `tr.groupby(sesion).cumsum()`: la suma de los rangos           |
//|   verdaderos de todas las barras del dia hasta la actual, no el  |
//|   maximo menos el minimo. Son dos cosas distintas y la segunda   |
//|   es siempre menor.                                              |
//|                                                                  |
//|   El primer TR de la serie es NaN y pandas lo suma como cero.    |
//|                                                                  |
//| LA MEDIA DE REFERENCIA ES POR SESION, NO POR BARRA               |
//|   `closes_only.rolling(range_n).mean().shift(1)`: la media del   |
//|   rango final de las 21 SESIONES anteriores, con la actual       |
//|   excluida. Veintiuna sesiones son un mes de reloj; veintiuna    |
//|   barras, un dia.                                                |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA ULTIMA SENAL, NO DESDE LA POSICION      |
//|   `bar_pos.where(entries).ffill()`: se reinicia en cada senal de |
//|   entrada, haya abierto el motor o no.                           |
//|                                                                  |
//| LAS HORAS SON FIJAS: 14 la apertura del contado, 20 el cierre.   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpRangeRatio = 1.1364846757200033;  // range_ratio
input int      InpRangeN     = 21;                  // range_n (SESIONES)
input int      InpTrendN     = 6;                   // trend_n
input int      InpMaxHold    = 31;                  // max_hold
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

#define AP_SESION 14
#define CI_SESION 20

CTesisArnes arnes;

datetime g_dia = 0;
double   g_cum = 0.0;
bool     g_hay_dia = false;

double g_finales[];      // rango final de las ultimas sesiones cerradas
int    g_nfin = 0;

int  g_desde = -1;       // barras desde la ultima SENAL de entrada

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

void EmpujarFinal(const double v)
  {
   if(g_nfin < InpRangeN)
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
     { g_dia = dia; g_cum = 0.0; g_hay_dia = true; }

   //--- TR de esta barra, acumulado dentro del dia.
   double tr = alto - bajo;
   if(previo > 0.0)
      tr = MathMax(alto - bajo, MathMax(MathAbs(alto - previo), MathAbs(bajo - previo)));
   g_cum += tr;

   MqlDateTime t;
   TimeToStruct(hora_barra, t);

   if(g_desde >= 0)
      g_desde++;

   bool entrada = false;

   if(t.hour == CI_SESION)
     {
      //--- La media usa las sesiones ANTERIORES: se consulta antes de empujar
      //--- la de hoy, que es lo que hace el shift(1) del fuente.
      double sma = 0.0;
      if(g_nfin >= InpRangeN && Media(1, InpTrendN, sma))
        {
         double suma = 0.0;
         for(int k = 0; k < g_nfin; k++) suma += g_finales[k];
         double media_rango = suma / InpRangeN;
         if(g_cum < InpRangeRatio * media_rango && cierre > sma)
            entrada = true;
        }
      EmpujarFinal(g_cum);
     }

   bool timeout = (g_desde >= 0) && (g_desde >= InpMaxHold);
   bool salida = (t.hour == AP_SESION) || timeout;

   if(entrada)
      g_desde = 0;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
