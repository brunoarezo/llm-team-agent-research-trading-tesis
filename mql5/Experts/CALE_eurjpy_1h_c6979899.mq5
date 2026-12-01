//+------------------------------------------------------------------+
//| CALE_eurjpy_1h_c6979899.mq5                                      |
//| Port de "Prima de riesgo del fin de semana en el euro-yen:       |
//| compra del lunes tras sesion de viernes debil".                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL VIERNES QUE CUENTA ES EL ULTIMO ANTERIOR A HOY, NO "AYER"     |
//|   El fuente calcula el retorno de cada viernes, lo desplaza una  |
//|   posicion en la secuencia de DIAS DE TRADING y despues hace     |
//|   `ffill`. El efecto neto: en cualquier barra, el valor vigente  |
//|   es el del ULTIMO viernes estrictamente anterior a hoy que      |
//|   tuviera barra en `entry_hour`.                                 |
//|                                                                  |
//|   Si un viernes es festivo o le falta esa hora, el `ffill` deja  |
//|   vigente el del viernes ANTERIOR. No es "el viernes pasado":    |
//|   es el ultimo disponible, que puede ser de hace dos semanas.     |
//|                                                                  |
//| EL RETORNO DEL VIERNES VA DE entry_hour AL CIERRE DE LA SESION   |
//|   `day_close / entry_price - 1`, con `entry_price` el cierre de  |
//|   la barra de `entry_hour` y `day_close` el cierre de la ULTIMA  |
//|   barra de ese viernes. No es el retorno del dia entero.          |
//|                                                                  |
//| LA MISMA HORA SIRVE PARA DOS COSAS                                |
//|   `entry_hour` marca a la vez el inicio del tramo del viernes y  |
//|   la hora de entrada del lunes. Es un solo parametro, no dos.     |
//|                                                                  |
//| EL STOP SE MIDE CONTRA EL CIERRE Y CON EL ATR DE LA ENTRADA       |
//|   `(entry_price - close) >= atr_mult * atr_at_entry`, los dos    |
//|   congelados al entrar. Es distinto de OVER_sp500_1h_8068656c,   |
//|   que compara el minimo.                                          |
//|                                                                  |
//| `entries` ESTA FILTRADA POR EL ESTADO                             |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpEntryHour = 6;                    // hora del tramo y de la entrada (entry_hour)
input double   InpDropThr   = 0.005337747274921664; // umbral del retorno del viernes (drop_thr)
input int      InpHoldBars  = 27;                   // plazo maximo (hold_bars)
input int      InpAtrPeriod = 21;                   // ventana del ATR (atr_period)
input double   InpAtrMult   = 2.064482426989357;    // stop en ATR (atr_mult)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

// Un viernes util puede quedar varias semanas atras si los intermedios
// fueron festivos o les faltaba la hora.
#define MAX_RETROCESO 3000

CTesisArnes arnes;

bool   siguiendo = false;
double precio_entrada = 0.0;
double atr_entrada = 0.0;
bool   hay_atr_entrada = false;
int    barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

int DiaPandas(const datetime t)
  {
   MqlDateTime d;
   TimeToStruct(t, d);
   return((d.day_of_week + 6) % 7);
  }

//+------------------------------------------------------------------+
//| Retorno del ultimo viernes ANTERIOR a hoy que tenga barra en     |
//| `entry_hour`: del cierre de esa barra al cierre de la sesion.    |
//+------------------------------------------------------------------+
bool RetornoUltimoViernes(const datetime dia_hoy, double &salida)
  {
   datetime dia_escaneado = 0;
   bool     escaneando = false;
   bool     es_viernes = false;
   double   cierre_sesion = 0.0;      // ultima barra cronologica de ese dia
   double   cierre_hora = 0.0;
   bool     hay_hora = false;

   for(int s = 1; s < MAX_RETROCESO; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0) break;
      datetime d = DiaDe(t);
      if(d == dia_hoy) continue;      // hoy no cuenta

      if(!escaneando || d != dia_escaneado)
        {
         // Se cerro el dia anterior: si servia, ya esta.
         if(escaneando && es_viernes && hay_hora && cierre_hora != 0.0)
           {
            salida = cierre_sesion / cierre_hora - 1.0;
            return(true);
           }
         // Empieza un dia mas viejo; esta barra es su ULTIMA cronologica.
         dia_escaneado = d;
         escaneando = true;
         es_viernes = (DiaPandas(t) == 4);
         cierre_sesion = iClose(_Symbol, _Period, s);
         hay_hora = false;
         cierre_hora = 0.0;
        }

      if(es_viernes)
        {
         MqlDateTime dt;
         TimeToStruct(t, dt);
         if(dt.hour == InpEntryHour)
           {
            cierre_hora = iClose(_Symbol, _Period, s);
            hay_hora = true;
           }
        }
     }
   return(false);
  }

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
   int dow = (d.day_of_week + 6) % 7;

   bool entrada = false, salida = false;

   if(siguiendo)
     {
      barras_dentro++;
      double adverso = precio_entrada - cierre;
      bool salta_stop = hay_atr_entrada && atr_entrada > 0.0
                        && adverso >= InpAtrMult * atr_entrada;
      if(salta_stop || barras_dentro >= InpHoldBars)
        {
         salida = true;
         siguiendo = false;
         hay_atr_entrada = false;
         barras_dentro = 0;
        }
     }
   else
     {
      if(dow == 0 && d.hour == InpEntryHour)
        {
         double ret_viernes;
         if(RetornoUltimoViernes(DiaDe(t), ret_viernes)
            && ret_viernes < InpDropThr)
           {
            double atr;
            hay_atr_entrada = MediaTr(InpAtrPeriod, atr);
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
