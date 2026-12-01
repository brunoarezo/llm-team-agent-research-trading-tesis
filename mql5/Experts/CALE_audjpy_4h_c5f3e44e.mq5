//+------------------------------------------------------------------+
//| CALE_audjpy_4h_c5f3e44e.mq5                                      |
//| Prima de reequilibrio de fin de semana en audjpy 4h: compra las  |
//| k_barras finales del viernes cuando el retorno reciente es       |
//| negativo y el rango medio esta contraido; suelta hold_bars       |
//| barras despues.                                                  |
//|                                                                  |
//| LAS DOS SENALES SON CRUDAS Y LA SALIDA ES LA ENTRADA DESPLAZADA  |
//|   exits = entries.shift(hold_bars): el fuente NO filtra por      |
//|   estado. Hay 467 entradas y 463 salidas para 176 operaciones,   |
//|   asi que el motor ignora las entradas con posicion abierta y    |
//|   las salidas en plano. El port es SIN ESTADO: evalua la misma   |
//|   condicion en la barra 1 (entrada) y en la barra 1+hold_bars    |
//|   (salida), y deja que la guarda haga el resto.                  |
//|                                                                  |
//| LA VENTANA SE CUENTA EN BARRAS DEL DIA NATURAL, NO EN HORAS      |
//|   bars_since_day_start es el cumcount sobre index.floor("D") y   |
//|   bars_per_day = 6 es una CONSTANTE del fuente, no un parametro: |
//|   in_window exige posicion >= 6 - k_barras. Hay dias con menos   |
//|   de seis barras, por eso el port cuenta barras hacia atras      |
//|   hasta cambiar de dia en vez de dividir la hora entre cuatro.   |
//|                                                                  |
//| EL PERCENTIL ES CAUSAL Y EXIGE LA VENTANA COMPLETA               |
//|   range_percentile = avg_range.rolling(n_perc).apply(            |
//|   lambda w: (w <= w[-1]).mean()), con min_periods = n_perc: un   |
//|   solo NaN en las n_perc medias anula el valor. Como avg_range   |
//|   es a su vez una media de n_ret barras, hacen falta             |
//|   n_perc + n_ret - 1 barras cerradas; si no estan, no hay senal. |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpKBarras    = 5;                  // k_barras
input int      InpNRet       = 9;                  // n_ret
input int      InpNPerc      = 58;                 // n_perc
input double   InpPercUmbral = 0.538967953164845;  // perc_umbral
input int      InpHoldBars   = 14;                 // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

//--- Constante del fuente: 24h / 4h. No es un parametro.
#define BARRAS_POR_DIA 6
#define TOPE_DIA       48

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Barras del mismo dia natural que preceden a `desp` (el cumcount).
int PosicionEnDia(const int desp, const datetime t)
  {
   long dia = (long)t / 86400;
   int cuenta = 0;
   for(int j = desp + 1; j <= desp + TOPE_DIA; j++)
     {
      datetime tj = iTime(_Symbol, _Period, j);
      if(tj == 0) break;                       // se agoto la historia
      if((long)tj / 86400 != dia) break;
      cuenta++;
     }
   return(cuenta);
  }

//+------------------------------------------------------------------+
//| La condicion de entrada CRUDA en la barra cerrada `desp`.        |
//+------------------------------------------------------------------+
bool EntradaEn(const int desp)
  {
   if(desp < 0 || InpNRet < 1 || InpNPerc < 1)
      return(false);

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);

   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.day_of_week != 5)                     // viernes: pandas 4, MqlDateTime 5
      return(false);
   if(PosicionEnDia(desp, t) < BARRAS_POR_DIA - InpKBarras)
      return(false);

   //--- ret_n = close / close.shift(n_ret) - 1 < 0
   double c[];
   int nc = InpNRet + 1;
   if(CopyClose(_Symbol, _Period, desp, nc, c) != nc) return(false);
   double base = c[0];                         // barra desp + n_ret
   if(base == 0.0) return(false);
   if(!((c[nc - 1] / base - 1.0) < 0.0))
      return(false);

   //--- range_percentile: n_perc medias moviles de n_ret rangos, la ultima
   //--- terminando en la propia barra `desp`.
   int m = InpNPerc + InpNRet - 1;
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp, m, h) != m) return(false);
   if(CopyLow(_Symbol,  _Period, desp, m, l) != m) return(false);

   double medias[];
   ArrayResize(medias, InpNPerc);
   for(int k = 0; k < InpNPerc; k++)
     {
      //--- indice cronologico del ultimo rango de esta media
      int fin = (m - InpNPerc) + k;
      double suma = 0.0;
      for(int q = fin - InpNRet + 1; q <= fin; q++)
         suma += (h[q] - l[q]);
      medias[k] = suma / InpNRet;
     }

   double actual = medias[InpNPerc - 1];       // w[-1]
   int menores = 0;
   for(int k = 0; k < InpNPerc; k++)
      if(medias[k] <= actual) menores++;

   double pct = (double)menores / (double)InpNPerc;
   return(pct <= InpPercUmbral);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = EntradaEn(1);
   bool salida  = EntradaEn(1 + InpHoldBars);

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
