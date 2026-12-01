//+------------------------------------------------------------------+
//| INTR_ndx_1h_1a1590fb.mq5                                         |
//| Port de "Patron horario semanal en el Nasdaq: compra de la       |
//| primera ventana del lunes tras cierre debil del viernes".         |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| "EL VIERNES" ES LA SESION ANTERIOR, NO EL VIERNES                 |
//|   `day_last.shift(1)` desplaza una POSICION del indice diario,   |
//|   no un dia de calendario. Cuando el lunes es festivo, o cuando  |
//|   falta la sesion del viernes, "la sesion anterior" es la que    |
//|   sea. El nombre de la variable dice viernes; el codigo dice la  |
//|   anterior, y es la anterior lo que se porta.                     |
//|                                                                  |
//| EL RETORNO DEL TRAMO SE TOMA EN LA ULTIMA BARRA DE ESA SESION    |
//|   `groupby(date)["rolling_ret"].last()`. `rolling_ret` es        |
//|   `close.pct_change(4)`, asi que el valor util es el de la       |
//|   ultima barra del dia anterior: el retorno de sus cuatro        |
//|   ultimas barras.                                                 |
//|                                                                  |
//| LA ENTRADA ES LA PRIMERA BARRA DEL LUNES PASADA LA HORA           |
//|   `hour > hora_apertura`, estrictamente mayor, y solo la         |
//|   PRIMERA de ese dia. Sin el deduplicado entraria en todas las   |
//|   barras del lunes que cumplan la condicion.                      |
//|                                                                  |
//| EL OBJETIVO SE MIDE EN ATR RELATIVO AL PRECIO DE ENTRADA          |
//|   `tp_level = tp_atr * (entry_atr / entry_price)`, comparado     |
//|   contra el retorno porcentual desde la entrada. No es una       |
//|   distancia en puntos: es un porcentaje.                          |
//|                                                                  |
//|   Tanto `entry_price` como `entry_atr` se congelan al entrar.    |
//|                                                                  |
//| `entries` ESTA FILTRADA POR EL ESTADO                             |
//|   El bucle hace `continue` mientras hay posicion, asi que        |
//|   entradas y salidas nunca coinciden.                             |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraApertura = 13;                  // hora tras la cual se busca (hora_apertura)
input int      InpTramoN       = 4;                   // barras finales del tramo (tramo_n)
input int      InpHoldBars     = 15;                  // plazo maximo (hold_bars)
input double   InpTpAtr        = 2.2957547651755856;  // objetivo en ATR (tp_atr)
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

// Fija del fuente.
#define ATR_N 24

#define MAX_RETROCESO 2000

CTesisArnes arnes;

bool     siguiendo = false;
double   precio_entrada = 0.0;
double   atr_entrada = 0.0;
bool     hay_atr_entrada = false;
int      barras_dentro = 0;
datetime dia_ultima_entrada = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//+------------------------------------------------------------------+
//| `close.pct_change(tramo_n)` en la barra `desplaz`.               |
//+------------------------------------------------------------------+
bool RetornoTramo(const int desplaz, double &salida)
  {
   double actual   = iClose(_Symbol, _Period, desplaz);
   double anterior = iClose(_Symbol, _Period, desplaz + InpTramoN);
   if(actual == 0.0 || anterior == 0.0) return(false);
   salida = actual / anterior - 1.0;
   return(true);
  }

//+------------------------------------------------------------------+
//| Retorno del tramo en la ULTIMA barra de la sesion anterior.      |
//+------------------------------------------------------------------+
bool RetornoSesionAnterior(const datetime dia_hoy, double &salida)
  {
   for(int s = 1; s < MAX_RETROCESO; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0) return(false);
      if(DiaDe(t) != dia_hoy)
         return(RetornoTramo(s, salida));   // primera de un dia mas viejo = su ultima
     }
   return(false);
  }

//+------------------------------------------------------------------+
bool MediaTr(const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, 1, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, 1, n, c) != n) return(false);
   double suma = 0.0;
   for(int k = 1; k < n; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   if(t == 0 || cierre == 0.0)
      return;

   MqlDateTime d;
   TimeToStruct(t, d);
   int dow = (d.day_of_week + 6) % 7;      // pandas: 0 = lunes
   datetime dia_hoy = DiaDe(t);

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      bool objetivo = false;
      if(hay_atr_entrada && precio_entrada != 0.0)
        {
         double ret = cierre / precio_entrada - 1.0;
         objetivo = ret >= InpTpAtr * (atr_entrada / precio_entrada);
        }
      if(objetivo || barras_dentro >= InpHoldBars)
        {
         salida = true;
         siguiendo = false;
         hay_atr_entrada = false;
         barras_dentro = 0;
        }
     }
   else
     {
      // Primera barra del lunes pasada la hora, una sola vez por dia.
      if(dow == 0 && d.hour > InpHoraApertura && dia_ultima_entrada != dia_hoy)
        {
         dia_ultima_entrada = dia_hoy;     // el deduplicado: se marca aunque no entre

         double tail;
         if(RetornoSesionAnterior(dia_hoy, tail) && tail < 0.0)
           {
            double atr;
            hay_atr_entrada = MediaTr(ATR_N, atr);
            atr_entrada = hay_atr_entrada ? atr : 0.0;
            entrada = true;
            siguiendo = true;
            precio_entrada = cierre;
            barras_dentro = 0;
           }
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
