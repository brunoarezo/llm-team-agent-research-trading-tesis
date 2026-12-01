//+------------------------------------------------------------------+
//| OVER_xauusd_1h_76156ee9.mq5                                      |
//| Prima overnight del oro sobre la sesion asiatica: compra a la    |
//| hora de entrada salvo que el rango reciente se haya disparado    |
//| frente a su mediana, y vende a la hora de salida.                |
//|                                                                  |
//| SIN HISTORIA, LA ENTRADA SE PERMITE                              |
//|   `filtro_ok = (ratio <= mult).fillna(True)`: si el rango de     |
//|   n_sesion barras o la mediana de 100 (min_periods=10) todavia   |
//|   no existen, el filtro vale VERDADERO y se entra. Es lo         |
//|   contrario del patron habitual (NaN = sin senal) y se replica.  |
//|                                                                  |
//| LA MEDIANA ES DE 100 POSICIONES CON MINIMO DE 10 OBSERVACIONES   |
//|   `rango_sesion.rolling(100, min_periods=10).median()`. Las      |
//|   primeras n_sesion-1 posiciones son NaN y no cuentan; la        |
//|   mediana se hace con las que haya a partir de 10. Con numero    |
//|   par pandas promedia las dos centrales.                         |
//|                                                                  |
//| EL RANGO INCLUYE LA BARRA QUE DECIDE                             |
//|   `high.rolling(n).max() - low.rolling(n).min()` sin shift:      |
//|   empieza en la barra 1.                                         |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada = 21;                  // hora_entrada
input int      InpHoraSalida  = 2;                   // hora_salida
input int      InpNSesion     = 20;                  // n_sesion
input double   InpMultRango   = 2.8180222222026554;  // mult_rango
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

#define VENTANA_MEDIANA 100
#define MIN_MEDIANA     10

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- `filtro_ok` de la barra 1: ratio <= mult_rango, o VERDADERO si el
//--- ratio no existe (rango o mediana NaN).
bool FiltroRango()
  {
   int necesarios  = VENTANA_MEDIANA + InpNSesion - 1;
   int disponibles = Bars(_Symbol, _Period) - 1;      // sin la barra viva
   int m = (int)MathMin(necesarios, disponibles);
   if(m < InpNSesion)
      return(true);                                   // rango NaN -> True

   double h[], l[];
   if(CopyHigh(_Symbol, _Period, 1, m, h) != m) return(true);
   if(CopyLow(_Symbol,  _Period, 1, m, l) != m) return(true);

   //--- rango[j] valido desde j = n_sesion - 1 (el array va de viejo a nuevo).
   double rango[];
   ArrayResize(rango, m);
   for(int j = 0; j < m; j++)
     {
      if(j < InpNSesion - 1) { rango[j] = 0.0; continue; }
      double hi = h[j], lo = l[j];
      for(int k = j - InpNSesion + 1; k < j; k++)
        {
         if(h[k] > hi) hi = h[k];
         if(l[k] < lo) lo = l[k];
        }
      rango[j] = hi - lo;
     }
   double actual = rango[m - 1];

   //--- Ventana de 100 posiciones terminando en la barra 1; solo cuentan
   //--- las posiciones con rango valido.
   double v[];
   int n = 0;
   int desde = (int)MathMax(0, m - VENTANA_MEDIANA);
   for(int j = desde; j < m; j++)
     {
      if(j < InpNSesion - 1) continue;
      ArrayResize(v, n + 1);
      v[n] = rango[j]; n++;
     }
   if(n < MIN_MEDIANA)
      return(true);                                   // mediana NaN -> True
   ArraySort(v);
   double mediana = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);

   //--- mediana == 0: 0/0 es NaN (True), x/0 es inf (False).
   if(mediana == 0.0)
      return(actual == 0.0);
   return((actual / mediana) <= InpMultRango);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   bool entrada = (t.hour == InpHoraEntrada) && FiltroRango();
   bool salida  = (t.hour == InpHoraSalida);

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
