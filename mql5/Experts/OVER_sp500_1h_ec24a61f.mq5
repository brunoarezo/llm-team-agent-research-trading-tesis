//+------------------------------------------------------------------+
//| OVER_sp500_1h_ec24a61f.mq5                                       |
//| Prima overnight del S&P: compra en la barra de hora_cierre si el |
//| ATR reciente esta comprimido respecto de su propia mediana y el  |
//| cierre queda en la zona alta del rango del dia; suelta en la     |
//| barra de hora_apertura.                                          |
//|                                                                  |
//| PORT SIN ESTADO                                                  |
//|   Todo se recalcula desde la historia con CopyXxx en cada barra: |
//|   no hay buffer que llenar "al pasar", asi que el adelanto del   |
//|   arranque del tester (barras en cache sobre las que no dispara  |
//|   OnTick) no deja nada a medias.                                 |
//|                                                                  |
//| LA MEDIANA DEL ATR TIENE VENTANA atr_n*3 E INCLUYE LA ACTUAL     |
//|   atr.rolling(atr_n*3, min_periods=atr_n*3).median(): 66 valores |
//|   de ATR, el de la barra que decide incluido, y todos deben      |
//|   existir. Como cada ATR necesita atr_n rangos verdaderos y cada |
//|   rango verdadero el cierre anterior, hacen falta atr_n*4+1      |
//|   barras; si CopyXxx devuelve menos, no hay senal.               |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL RANGO VERDADERO, NO WILDER            |
//|   Se calcula a mano; iATR daria otra serie.                      |
//|                                                                  |
//| EL RANGO DEL DIA ES ACUMULADO Y DE DIA NATURAL                   |
//|   groupby(index.normalize()).cummax()/cummin(): solo las barras  |
//|   ya vistas del mismo dia (iTime/86400), y con                   |
//|   replace(0, NaN) un rango nulo anula la senal. El umbral del    |
//|   cierre es estricto: pct_en_rango > umbral_tercio, y el de la   |
//|   compresion tambien: rango_ratio < umbral_compresion.           |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpAtrN             = 22;                 // atr_n
input double   InpUmbralCompresion = 0.977575332961457;  // umbral_compresion
input double   InpUmbralTercio     = 0.768342002367425;  // umbral_tercio
input int      InpHoraCierre       = 16;                 // hora_cierre
input int      InpHoraApertura     = 6;                  // hora_apertura
input string   InpSalida           = "trades_mt5.csv";
input datetime InpDesde            = D'2018.01.01';
input datetime InpHasta            = D'2026.05.09';

#define TOPE_DIA 200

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
   if(st.hour != InpHoraCierre)
      return(false);
   if(InpAtrN < 1)
      return(false);

   int vm    = InpAtrN * 3;          // ventana de la mediana
   int total = InpAtrN + vm + 1;     // barras a copiar (una extra por el TR)

   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);

   double tr[];
   ArrayResize(tr, total);
   tr[0] = 0.0;                      // sin cierre previo: no se usa
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      tr[k] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }

   //--- Los vm ultimos ATR, el de la barra desp incluido.
   double atr[];
   ArrayResize(atr, vm);
   int escritos = 0;
   for(int j = total - vm; j <= total - 1; j++)
     {
      double suma = 0.0;
      for(int q = j - InpAtrN + 1; q <= j; q++) suma += tr[q];
      atr[escritos] = suma / InpAtrN;
      escritos++;
     }
   if(escritos != vm)
      return(false);

   double actual = atr[vm - 1];
   double orden[];
   ArrayResize(orden, vm);
   for(int k = 0; k < vm; k++) orden[k] = atr[k];
   ArraySort(orden);
   double mediana = (vm % 2 == 1) ? orden[vm / 2]
                                  : 0.5 * (orden[vm / 2 - 1] + orden[vm / 2]);
   if(mediana == 0.0)
      return(false);                 // replace(0, NaN)
   if(!(actual / mediana < InpUmbralCompresion))
      return(false);

   //--- Rango del dia natural acumulado hasta la barra desp.
   double dh = h[total - 1];
   double dl = l[total - 1];
   long dia = (long)t / 86400;
   for(int j = desp + 1; j <= desp + TOPE_DIA; j++)
     {
      datetime tj = iTime(_Symbol, _Period, j);
      if(tj == 0 || (long)tj / 86400 != dia) break;
      double hj = iHigh(_Symbol, _Period, j);
      double lj = iLow(_Symbol,  _Period, j);
      if(hj > dh) dh = hj;
      if(lj < dl) dl = lj;
     }
   double rango_dia = dh - dl;
   if(rango_dia <= 0.0)
      return(false);                 // replace(0, NaN)

   double cierre = c[total - 1];
   double pct = (cierre - dl) / rango_dia;
   return(pct > InpUmbralTercio);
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
   bool salida  = (st.hour == InpHoraApertura);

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
