//+------------------------------------------------------------------+
//| OVER_sp500_1h_eda1085a.mq5                                       |
//| Prima overnight del S&P: compra en la ultima barra de la sesion  |
//| de contado (hora fija 15) si el cierre quedo en una banda        |
//| centrada del rango de la sesion y esa sesion no fue mas ancha    |
//| que rango_mult veces el rango medio de las vol_n sesiones        |
//| previas; suelta en la primera barra de la sesion (hora 9).       |
//|                                                                  |
//| LAS HORAS DE SESION NO SON PARAMETROS                            |
//|   OPEN_HOUR = 9 y CLOSE_HOUR = 16 son constantes del fuente. La  |
//|   sesion son las barras con hora en [9, 16); la barra que decide |
//|   es la de hora 15 y la de salida la de hora 9.                  |
//|                                                                  |
//| PORT SIN ESTADO: TODO SE RECORRE HACIA ATRAS                     |
//|   El rango de la sesion en curso es el cummax/cummin de las      |
//|   barras EN SESION del mismo dia natural ya vistas, y el rango   |
//|   medio previo es la media de los rangos de sesion de los vol_n  |
//|   dias del indice inmediatamente anteriores. Un solo recorrido   |
//|   hacia atras desde la barra 1 resuelve los dos, sin buffer que  |
//|   calentar cuando el tester adelanta el arranque.                |
//|                                                                  |
//| SON LOS vol_n DIAS DEL INDICE, NO LOS vol_n DIAS HABILES         |
//|   daily_range.rolling(vol_n).mean().shift(1) corre sobre la      |
//|   serie diaria construida con groupby(date): sus posiciones son  |
//|   las fechas que existen en el indice. Una fecha con barras pero |
//|   sin ninguna en sesion da rango NaN y, con min_periods igual a  |
//|   la ventana, anula la media: aqui eso se traduce en no emitir   |
//|   senal.                                                         |
//|                                                                  |
//| LA BANDA Y EL FILTRO DE RANGO                                    |
//|   close_position entre 0.5-band_width y 0.5+band_width, ambos    |
//|   inclusive, con replace(0, NaN) en el denominador; y            |
//|   session_range_so_far <= rango_mult * avg_range_prior. El       |
//|   `valid` del fuente exige ademas que las tres series no sean    |
//|   NaN.                                                           |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//|                                                                  |
//| EL DIA MAS VIEJO DEL RECORRIDO HAY QUE VOLCARLO A MANO           |
//|   El bucle hacia atras cierra un dia cuando ve una barra del dia |
//|   anterior. En el arranque de la historia no hay tal barra, asi  |
//|   que el dia mas viejo quedaba sin contar y faltaba un dia en la |
//|   ventana: la primera senal posible (2018-01-18 15:00, ventana   |
//|   2018-01-02..2018-01-17) no se emitia. Se vuelca al salir del   |
//|   bucle por falta de historia, donde el dia ya esta completo.    |
//|                                                                  |
//| LA OPERACION ABIERTA AL FINAL DEL PERIODO NO EMPAREJA            |
//|   La senal de la ultima barra de sesion del periodo abre una     |
//|   posicion que el arnes liquida en la ultima barra. Python la    |
//|   abre igual, pero su cierre forzado no tiene barra siguiente en |
//|   la que ejecutarse y el conciliador la descarta. Queda como     |
//|   huerfana de MT5 (1 de 1294): es el corte del periodo, no una   |
//|   divergencia de logica.                                         |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpBandWidth = 0.37213040877830234; // band_width
input double   InpRangoMult = 1.522440384351263;   // rango_mult
input int      InpVolN      = 12;                  // vol_n
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define HORA_APERTURA 9
#define HORA_CIERRE   16
#define TOPE_BUSQUEDA 4000

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Senal de entrada en la barra cerrada `desp`.
bool EntradaEn(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.hour != HORA_CIERRE - 1)
      return(false);
   if(InpVolN < 1)
      return(false);

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);

   double rangos[];
   ArrayResize(rangos, InpVolN);
   int ndias = 0;

   double sh = TESIS_VACIO, sl = TESIS_VACIO;   // sesion en curso
   double dh = TESIS_VACIO, dl = TESIS_VACIO;   // dia que se esta acumulando
   long dia_act = (long)t / 86400;
   bool primera = true;
   bool fin_historia = false;

   for(int j = desp; j <= desp + TOPE_BUSQUEDA; j++)
     {
      datetime tj = iTime(_Symbol, _Period, j);
      if(tj == 0) { fin_historia = true; break; }
      long dj = (long)tj / 86400;
      if(dj != dia_act)
        {
         if(primera)
           { sh = dh; sl = dl; primera = false; }
         else
           {
            rangos[ndias] = (EsVacio(dh) || EsVacio(dl)) ? TESIS_VACIO : (dh - dl);
            ndias++;
            if(ndias >= InpVolN) break;
           }
         dia_act = dj;
         dh = TESIS_VACIO;
         dl = TESIS_VACIO;
        }
      MqlDateTime sj;
      TimeToStruct(tj, sj);
      if(sj.hour >= HORA_APERTURA && sj.hour < HORA_CIERRE)
        {
         double hj = iHigh(_Symbol, _Period, j);
         double lj = iLow(_Symbol,  _Period, j);
         if(EsVacio(dh) || hj > dh) dh = hj;
         if(EsVacio(dl) || lj < dl) dl = lj;
        }
     }

   //--- El dia mas viejo solo se vuelca al cruzar a uno anterior, asi que si el
   //--- recorrido se queda sin historia queda pendiente. Ese dia esta completo
   //--- (se vieron todas sus barras) y en pandas es una posicion mas de la
   //--- serie diaria, que cuenta para el rolling: sin este volcado la primera
   //--- senal posible del periodo se pierde. Paso en 2018-01-18 15:00, cuyos
   //--- 12 dias previos empiezan en 2018-01-02, la primera fecha del indice.
   if(fin_historia && !primera && ndias < InpVolN)
     {
      rangos[ndias] = (EsVacio(dh) || EsVacio(dl)) ? TESIS_VACIO : (dh - dl);
      ndias++;
     }

   if(ndias < InpVolN)
      return(false);
   if(EsVacio(sh) || EsVacio(sl))
      return(false);

   double rango = sh - sl;
   if(rango <= 0.0)
      return(false);                       // replace(0, NaN) -> close_position NaN

   double pos = (cierre - sl) / rango;
   double pmin = 0.5 - InpBandWidth;
   double pmax = 0.5 + InpBandWidth;
   if(!(pos >= pmin && pos <= pmax))
      return(false);

   double suma = 0.0;
   for(int q = 0; q < InpVolN; q++)
     {
      if(EsVacio(rangos[q])) return(false); // un NaN anula la media
      suma += rangos[q];
     }
   double media = suma / InpVolN;

   return(rango <= InpRangoMult * media);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   if(t == 0)
      return;
   MqlDateTime st;
   TimeToStruct(t, st);

   bool entrada = EntradaEn(1);
   bool salida  = (st.hour == HORA_APERTURA);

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
