//+------------------------------------------------------------------+
//| ESTA_ni225_1h_79347995.mq5                                       |
//| Sobrenoche en el Nikkei: compra al cierre de la sesion de        |
//| contado si la volatilidad del dia cae en una banda intermedia, y |
//| suelta en la primera barra de la sesion siguiente.               |
//|                                                                  |
//| TRES ACUMULADORES QUE NO SE PUEDEN CALCULAR MIRANDO ATRAS        |
//|   Este port no puede leer N barras y decidir, como los otros:    |
//|   dos de sus tres piezas dependen de la historia entera.         |
//|                                                                  |
//|   1) La volatilidad es EXPANDIDA DENTRO DEL DIA: en la barra de  |
//|      cierre usa TODOS los retornos de sesion de ese dia, que son |
//|      tantos como barras lleve la sesion. Se acumula al vuelo y   |
//|      se reinicia al cambiar de fecha.                            |
//|                                                                  |
//|   2) El percentil compara esa volatilidad contra las 84          |
//|      ANTERIORES BARRAS DE CIERRE — no contra las 84 barras       |
//|      anteriores. Entre dos barras de cierre hay un dia entero,   |
//|      asi que la ventana abarca meses. Se guarda una cola de las  |
//|      ultimas 84 volatilidades de cierre.                         |
//|                                                                  |
//|   3) La salida es la PRIMERA barra del dia con hora >=           |
//|      hora_apertura, que no siempre es la barra de hora_apertura: |
//|      si esa hora falta ese dia, sale en la siguiente que haya.   |
//|      Hace falta una marca de "ya sali hoy".                      |
//|                                                                  |
//| EL PERCENTIL ES INCLUSIVO Y CUENTA CONSIGO MISMO                 |
//|   `(window <= last).sum() / len(window)`: la propia observacion  |
//|   entra en el numerador, asi que el maximo posible es 1,0 y      |
//|   nunca 83/84. Un percentil exclusivo desplazaria la banda.      |
//|                                                                  |
//| LA DESVIACION ES ddof=1 Y EXIGE DOS OBSERVACIONES               |
//|   `expanding(min_periods=2).std()`. Con una sola no hay valor.   |
//|                                                                  |
//| LOS RETORNOS SON DE LA SESION, PERO SE CALCULAN CON LA BARRA     |
//| ANTERIOR SEA DE SESION O NO                                      |
//|   `ret = close.pct_change()` se calcula sobre la serie COMPLETA  |
//|   y solo despues se enmascara por sesion. El primer retorno de   |
//|   la sesion compara con el cierre de la barra previa, que es de  |
//|   la noche anterior. Calcularlo solo dentro de la sesion daria   |
//|   una serie distinta y una volatilidad distinta.                 |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraApertura = 9;                    // hora_apertura
input int      InpHoraCierre   = 14;                   // hora_cierre
input int      InpVolN         = 84;                   // vol_n
input double   InpPctMin       = 0.3393560053287363;   // pct_min
input double   InpPctMax       = 0.7624219589443278;   // pct_max
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnes arnes;

//--- Retornos de sesion del dia en curso.
double   g_ret[];
int      g_nret = 0;
datetime g_dia = 0;
bool     g_salido_hoy = false;

//--- Cola de las ultimas InpVolN volatilidades de barra de cierre.
double g_cierres[];
int    g_ncierres = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Desviacion ddof=1 de los retornos acumulados hoy. Falso si hay < 2.
bool VolSesion(double &salida)
  {
   if(g_nret < 2)
      return(false);
   double s = 0.0;
   for(int k = 0; k < g_nret; k++) s += g_ret[k];
   double m = s / g_nret;
   double sc = 0.0;
   for(int k = 0; k < g_nret; k++) sc += (g_ret[k] - m) * (g_ret[k] - m);
   salida = MathSqrt(sc / (g_nret - 1));       // ddof=1
   return(true);
  }

//--- Percentil INCLUSIVO del ultimo valor dentro de la cola.
double PercentilDelUltimo(void)
  {
   double ultimo = g_cierres[g_ncierres - 1];
   int cuenta = 0;
   for(int k = 0; k < g_ncierres; k++)
      if(g_cierres[k] <= ultimo)
         cuenta++;
   return((double)cuenta / g_ncierres);
  }

//--- Empuja en la cola, descartando la mas vieja al pasar de InpVolN.
void EmpujarCierre(const double v)
  {
   if(g_ncierres < InpVolN)
     {
      ArrayResize(g_cierres, g_ncierres + 1);
      g_cierres[g_ncierres] = v;
      g_ncierres++;
      return;
     }
   for(int k = 1; k < g_ncierres; k++)
      g_cierres[k - 1] = g_cierres[k];
   g_cierres[g_ncierres - 1] = v;
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime hora_barra = iTime(_Symbol, _Period, 1);
   double cierre  = iClose(_Symbol, _Period, 1);
   double anterior = iClose(_Symbol, _Period, 2);
   if(cierre <= 0.0 || anterior <= 0.0)
      return;

   datetime dia = hora_barra - (hora_barra % 86400);
   if(dia != g_dia)
     {
      g_dia = dia;
      g_nret = 0;
      ArrayResize(g_ret, 0);
      g_salido_hoy = false;
     }

   MqlDateTime t;
   TimeToStruct(hora_barra, t);

   //--- El retorno se calcula contra la barra ANTERIOR, sea de sesion o no.
   if(t.hour >= InpHoraApertura && t.hour <= InpHoraCierre)
     {
      double r = cierre / anterior - 1.0;
      ArrayResize(g_ret, g_nret + 1);
      g_ret[g_nret] = r;
      g_nret++;
     }

   bool entrada = false, salida = false;

   if(t.hour == InpHoraCierre)
     {
      double vol = 0.0;
      if(VolSesion(vol))
        {
         EmpujarCierre(vol);
         if(g_ncierres >= InpVolN)
           {
            double p = PercentilDelUltimo();
            double lo = MathMin(InpPctMin, InpPctMax);
            double hi = MathMax(InpPctMin, InpPctMax);
            if(p >= lo && p <= hi)
               entrada = true;
           }
        }
     }

   //--- Primera barra del dia con hora >= apertura, no necesariamente la de
   //--- hora_apertura: si esa hora falta, sale en la siguiente que exista.
   if(t.hour >= InpHoraApertura && !g_salido_hoy)
     {
      salida = true;
      g_salido_hoy = true;
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
