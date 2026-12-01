//+------------------------------------------------------------------+
//| OVER_ndx_2h_45029909.mq5                                         |
//| Prima overnight del Nasdaq en barras de 2h: compra la barra que  |
//| cierra la sesion de contado (hora fija 16) cuando la volatilidad |
//| realizada esta por debajo de su propia mediana movil, y suelta   |
//| exactamente hold_bars barras despues.                            |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 18 VECES                     |
//|   exits = entries.shift(hold_bars, fill_value=False): la salida  |
//|   es la senal de entrada de hace hold_bars barras, cruda. Con    |
//|   1.097 entradas y 1.096 salidas para 1.076 operaciones, en 18   |
//|   barras coinciden las dos y from_signals, llamado sin           |
//|   conflict_mode, NO abre ni cierra. Sin la guarda el port        |
//|   cerraria y volveria a abrir en esas barras.                    |
//|                                                                  |
//| PORT SIN ESTADO: LA SALIDA SE RECALCULA EN EL DESPLAZAMIENTO     |
//|   En vez de guardar un anillo de senales, la salida de la barra  |
//|   1 es la entrada evaluada en la barra 1 + hold_bars. Asi no hay |
//|   buffer que calentar y el adelanto del arranque del tester      |
//|   (que no dispara OnTick sobre las barras de historia) no        |
//|   cambia nada.                                                   |
//|                                                                  |
//| LA MEDIANA ES DE VOLATILIDADES, NO DE RETORNOS                   |
//|   realized_vol = std muestral (ddof=1) de los vol_n ultimos      |
//|   retornos logaritmicos; vol_median = mediana de las med_n       |
//|   ultimas realized_vol, la actual INCLUIDA (no hay shift). Con   |
//|   min_periods igual a la ventana hacen falta vol_n+med_n         |
//|   cierres; si falta uno no hay senal. La comparacion es          |
//|   estricta: realized_vol < vol_median.                           |
//|                                                                  |
//| LA HORA DE CIERRE NO ES PARAMETRO: _CLOSE_HOUR = 16 es constante |
//|   del fuente, asi que va como #define.                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpVolN     = 7;   // vol_n
input int      InpMedN     = 37;  // med_n
input int      InpHoldBars = 10;  // hold_bars
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define HORA_CIERRE_SESION 16

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Senal de entrada cruda en la barra cerrada `desp`.
bool EntradaEn(const int desp)
  {
   if(desp < 0) return(false);
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.hour != HORA_CIERRE_SESION)
      return(false);
   if(InpVolN < 2 || InpMedN < 1)
      return(false);

   int n = InpVolN + InpMedN;          // cierres necesarios
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n)
      return(false);

   int m = n - 1;                      // retornos logaritmicos
   double lr[];
   ArrayResize(lr, m);
   for(int k = 0; k < m; k++)
     {
      if(c[k] <= 0.0 || c[k + 1] <= 0.0) return(false);
      lr[k] = MathLog(c[k + 1] / c[k]);
     }

   //--- Una desviacion muestral por cada posicion con ventana completa:
   //--- salen exactamente med_n valores, el ultimo es el de la barra desp.
   double rv[];
   ArrayResize(rv, InpMedN);
   int escritos = 0;
   for(int j = InpVolN - 1; j < m; j++)
     {
      double suma = 0.0;
      for(int q = j - InpVolN + 1; q <= j; q++) suma += lr[q];
      double media = suma / InpVolN;
      double acum = 0.0;
      for(int q = j - InpVolN + 1; q <= j; q++) acum += (lr[q] - media) * (lr[q] - media);
      if(escritos >= InpMedN) return(false);
      rv[escritos] = MathSqrt(acum / (InpVolN - 1));
      escritos++;
     }
   if(escritos != InpMedN)
      return(false);

   double actual = rv[InpMedN - 1];
   double orden[];
   ArrayResize(orden, InpMedN);
   for(int k = 0; k < InpMedN; k++) orden[k] = rv[k];
   ArraySort(orden);
   double mediana = (InpMedN % 2 == 1)
                    ? orden[InpMedN / 2]
                    : 0.5 * (orden[InpMedN / 2 - 1] + orden[InpMedN / 2]);

   return(actual < mediana);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = EntradaEn(1);
   //--- exits = entries.shift(hold_bars): la senal de hace hold_bars barras.
   bool salida  = EntradaEn(1 + InpHoldBars);

   //--- Conflicto: 18 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
