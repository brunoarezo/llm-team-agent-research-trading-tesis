//+------------------------------------------------------------------+
//| INTR_sp500_1h_039710dc.mq5                                       |
//| Port de "Patron de dia de la semana en sp500 1h: compra del      |
//| tramo de reapertura del lunes tras cierre debil del viernes".    |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL RETORNO DEL VIERNES ES DE CALENDARIO, NO DE SESION            |
//|   `f_lunes - 3 dias` y `f_lunes - 4 dias`: viernes y jueves por  |
//|   FECHA. Si alguno de los dos no tiene barras (festivo), el      |
//|   retorno es NaN y ese lunes no entra. No es "la sesion          |
//|   anterior" como en otros ports INTR.                            |
//|   Se toma el ULTIMO cierre de cada uno de esos dos dias:         |
//|   caminando hacia atras, la primera barra que se ve de una fecha |
//|   es su ultima barra cronologica.                                |
//|                                                                  |
//| LA ENTRADA ES LA PRIMERA BARRA DEL DIA CON hour >= hora_entrada  |
//|   `cumsum == 1` por fecha. Como las horas crecen dentro del dia, |
//|   equivale a: la barra 1 tiene hour >= 12 y la barra 2 es de     |
//|   otro dia o tiene hour < 12.                                    |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA DESPLAZADA hold_bars                     |
//|   `exits = entries.shift(hold_bars)`. Buffer circular. La        |
//|   mascara de salida se enciende aunque el motor no estuviera     |
//|   dentro, y el arnes solo cierra si hay posicion.                |
//|                                                                  |
//| ENTRADAS Y SALIDAS SON CRUDAS                                    |
//|   Conflictos medidos (entrada y salida en la misma barra): 0.    |
//|   La guarda se deja igual, por uniformidad.                      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpHoraEntrada   = 12;                   // hora minima de la primera barra (hora_entrada)
input double   InpUmbralViernes = 0.02216124579447737;  // retorno maximo del viernes (umbral_viernes)
input int      InpNTendencia    = 29;                   // media de tendencia (n_tendencia)
input int      InpHoldBars      = 8;                    // barras hasta la salida (hold_bars)
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

#define MAX_HOLD      64
#define MAX_RETROCESO 400

CTesisArnes arnes;

// Buffer circular con las ultimas `hold_bars` entradas.
bool historial[MAX_HOLD];
int  cursor = 0;

int OnInit()
  {
   for(int i = 0; i < MAX_HOLD; i++) historial[i] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//+------------------------------------------------------------------+
//| Cierre del viernes (lunes - 3 dias) sobre el del jueves          |
//| (lunes - 4 dias), ambos como ULTIMO cierre de esa fecha.         |
//| Si falta cualquiera de los dos dias, no hay retorno (NaN).       |
//+------------------------------------------------------------------+
bool RetornoViernes(const datetime dia_lunes, double &salida)
  {
   datetime f_viernes = dia_lunes - 3 * 86400;
   datetime f_jueves  = dia_lunes - 4 * 86400;
   bool hay_v = false, hay_j = false;
   double cv = 0.0, cj = 0.0;

   for(int s = 1; s < MAX_RETROCESO; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0) break;
      datetime d = DiaDe(t);
      if(d < f_jueves) break;
      if(d == f_viernes && !hay_v)
        {
         cv = iClose(_Symbol, _Period, s);
         hay_v = true;
        }
      else if(d == f_jueves && !hay_j)
        {
         cj = iClose(_Symbol, _Period, s);
         hay_j = true;
         break;
        }
     }
   if(!hay_v || !hay_j) return(false);
   if(cj == 0.0) return(false);         // `c_jueves != 0`, si no NaN
   salida = cv / cj - 1.0;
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

   // `primera_barra_valida`: cond_hora y cumsum por fecha == 1.
   bool primera = false;
   if(d.hour >= InpHoraEntrada)
     {
      datetime t2 = iTime(_Symbol, _Period, 2);
      if(t2 == 0)
         primera = true;
      else
        {
         MqlDateTime d2;
         TimeToStruct(t2, d2);
         primera = (DiaDe(t2) != dia_hoy) || (d2.hour < InpHoraEntrada);
        }
     }

   bool entrada = false;
   if(dow == 0 && primera)
     {
      double sma, ret;
      if(MediaCierres(1, InpNTendencia, sma) && cierre > sma
         && RetornoViernes(dia_hoy, ret) && ret < InpUmbralViernes)
         entrada = true;
     }

   // `exits = entries.shift(hold_bars)`: la de hace exactamente hold_bars.
   int atras = (cursor - InpHoldBars + MAX_HOLD * 2) % MAX_HOLD;
   bool salida = historial[atras];

   historial[cursor] = entrada;
   cursor = (cursor + 1) % MAX_HOLD;

   //--- Conflicto: 0 barras medidas. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
