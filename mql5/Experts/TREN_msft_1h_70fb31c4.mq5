//+------------------------------------------------------------------+
//| TREN_msft_1h_70fb31c4.mq5                                        |
//| Compra del retroceso en msft 1h: en la primera barra de cada     |
//| dia, si el dia anterior cerro en su cuartil bajo, con retorno    |
//| por debajo de ret_umbral y sobre la media de n_tendencia barras. |
//| Sale por plazo (hold_bars desde la ultima entrada cruda), por    |
//| cierre sobre el maximo del dia previo a esa entrada o por cierre |
//| bajo la media.                                                   |
//|                                                                  |
//| LA SESION ES EL DIA NATURAL DEL INDICE, Y LA PREVIA ES EL DIA    |
//| ANTERIOR CON DATOS                                               |
//|   `df.index.normalize()` agrupa por fecha; `sess_df.shift(1)`    |
//|   salta a la sesion anterior de la lista, no al dia natural      |
//|   anterior: tras un fin de semana es el viernes. El port toma    |
//|   las barras del dia de la barra desp+1 (la ultima del dia       |
//|   previo), acotadas a InpDesde como el dataset.                  |
//|   quartile = (cierre - min) / ((max - min) + 1e-9);              |
//|   return = cierre / apertura - 1; sma_end = la media de la       |
//|   ultima barra de ese dia.                                       |
//|                                                                  |
//| LA SALIDA NO TIENE ESTADO: SE BUSCA LA ULTIMA ENTRADA HACIA ATRAS|
//|   El fuente toma la ultima entrada CRUDA (np.maximum.accumulate) |
//|   y sale si han pasado >= hold_bars barras, si el cierre supera  |
//|   el maximo del dia previo a esa entrada o si queda bajo la      |
//|   media actual. El port busca una entrada en las hold_bars - 1   |
//|   barras anteriores y en la propia: si no la hay, el plazo ya se |
//|   cumplio y la salida vale verdadero. Antes de la primera        |
//|   entrada del dataset el fuente da falso, pero ahi el arnes      |
//|   nunca esta abierto y la salida no hace nada. Replicado en      |
//|   Python: 0 salidas distintas desde la primera entrada.          |
//|                                                                  |
//| LAS MEDIAS SE SUMAN CON COMPENSACION (Kahan)                     |
//|   pandas suma la media movil con compensacion: hay una barra con |
//|   cierre == media exacta que la suma ingenua da 1 ulp por debajo.|
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 94 VECES (medido en Python): |
//|   la salida por maximo o por media se evalua en la propia barra  |
//|   de entrada. El motor ignora las dos: guarda obligatoria.       |
//|                                                                  |
//| SIN ESTADO PROPIO: no hace falta Calentar().                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNTendencia = 80;                        // n_tendencia
input double   InpQCierre    = 0.49569615464334027;       // q_cierre
input double   InpRetUmbral  = -0.0002360067025668113;    // ret_umbral
input int      InpHoldBars   = 32;                        // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define EPS_RANGO 1e-9

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- df.index.normalize(): la medianoche de la fecha de la barra.
datetime Dia(const datetime t) { return((datetime)((long)t - ((long)t % 86400))); }

//--- Media de `n` cierres que terminan en `desp`, suma compensada.
//--- Falso si la ventana empieza antes de InpDesde.
bool Media(const int desp, const int n, double &salida)
  {
   datetime t0 = iTime(_Symbol, _Period, desp + n - 1);
   if(t0 <= 0 || t0 < InpDesde) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0, comp = 0.0;
   for(int k = 0; k < n; k++)
     {
      double y = c[k] - comp;
      double t = s + y;
      comp = (t - s) - y;
      s = t;
     }
   salida = s / n;
   return(true);
  }

//--- Senal cruda de entrada de la barra `desp`. Si la hay, devuelve el
//--- maximo del dia previo (prev_high), que fija la salida por ruptura.
bool EntradaEn(const int desp, double &alto_prev)
  {
   datetime t  = iTime(_Symbol, _Period, desp);
   datetime tp = iTime(_Symbol, _Period, desp + 1);
   if(t <= 0 || tp <= 0 || tp < InpDesde) return(false);
   if(Dia(t) == Dia(tp)) return(false);               // no es la primera barra del dia

   //--- El dia previo: desde desp+1 hacia atras mientras sea la misma fecha.
   datetime dia_prev = Dia(tp);
   double sh = iHigh(_Symbol, _Period, desp + 1);
   double sl = iLow(_Symbol, _Period, desp + 1);
   double sc = iClose(_Symbol, _Period, desp + 1);
   double so = iOpen(_Symbol, _Period, desp + 1);
   int k = desp + 2;
   while(true)
     {
      datetime tk = iTime(_Symbol, _Period, k);
      if(tk <= 0 || tk < InpDesde || Dia(tk) != dia_prev) break;
      double hk = iHigh(_Symbol, _Period, k);
      double lk = iLow(_Symbol, _Period, k);
      if(hk > sh) sh = hk;
      if(lk < sl) sl = lk;
      so = iOpen(_Symbol, _Period, k);
      k++;
     }
   if(sc <= 0.0 || so <= 0.0) return(false);

   double sma_end = 0.0;
   if(!Media(desp + 1, InpNTendencia, sma_end)) return(false);

   double cuartil = (sc - sl) / ((sh - sl) + EPS_RANGO);
   double retorno = sc / so - 1.0;

   if(!(cuartil < InpQCierre && sc > sma_end && retorno < InpRetUmbral))
      return(false);
   alto_prev = sh;
   return(true);
  }

//--- exits del fuente en la barra `desp`.
bool Salida(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);
   for(int k = 0; k < InpHoldBars; k++)
     {
      double alto = 0.0;
      if(!EntradaEn(desp + k, alto))
         continue;
      //--- Ultima entrada a k < hold_bars barras: el plazo no se cumplio.
      if(c > alto) return(true);
      double sma = 0.0;
      return(Media(desp, InpNTendencia, sma) && c < sma);
     }
   return(true);                                       // plazo cumplido
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double alto = 0.0;
   bool entrada = EntradaEn(1, alto);
   bool salida  = Salida(1);

   //--- Conflicto: 94 barras medidas en Python. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
