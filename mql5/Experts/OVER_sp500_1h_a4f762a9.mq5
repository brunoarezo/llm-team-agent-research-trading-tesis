//+------------------------------------------------------------------+
//| OVER_sp500_1h_a4f762a9.mq5                                       |
//| Prima overnight del S&P: compra la barra que cierra la sesion    |
//| de contado (hora fija 15) cuando el cierre queda en la parte     |
//| baja del rango de las ultimas sesion_bars barras pero la sesion  |
//| anterior no capitulo; suelta hold_bars barras despues.           |
//|                                                                  |
//| PORT SIN ESTADO: LA SALIDA ES LA ENTRADA DESPLAZADA              |
//|   exits = entries.shift(hold_bars): la salida de la barra 1 es   |
//|   la senal de entrada evaluada en la barra 1 + hold_bars, cruda  |
//|   y sin mirar si hay posicion. Recalcularla en el                |
//|   desplazamiento evita llevar un anillo de senales y con el      |
//|   evita tener que calentarlo cuando el tester adelanta el        |
//|   arranque.                                                      |
//|                                                                  |
//| EL FILTRO DE CAPITULACION SE MIDE EN SESIONES, NO EN BARRAS      |
//|   session_close son solo las barras de hora 15. Para la sesion   |
//|   k: prev_close es la sesion k-1 y min_prev_n es el minimo de    |
//|   las sesiones k-2 .. k-(rango_n+1) (shift(2) + rolling          |
//|   rango_n). Hacen falta rango_n+1 cierres de sesion anteriores;  |
//|   si no estan, no hay senal. La comparacion es estricta:         |
//|   prev_close > min_prev_n.                                       |
//|                                                                  |
//| EL RANGO DE POSICION SI ES DE BARRAS                             |
//|   high.rolling(sesion_bars).max() y low.rolling(...).min()       |
//|   INCLUYEN la barra que decide, y el denominador lleva           |
//|   replace(0, NaN): con rango nulo no hay senal. El umbral es     |
//|   <= pct_debil.                                                  |
//|                                                                  |
//| HORA_CIERRE_SESION = 15 es constante del fuente, no un input.    |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpSesionBars = 21;                  // sesion_bars
input int      InpRangoN     = 7;                   // rango_n
input double   InpPctDebil   = 0.38795205306809155; // pct_debil
input int      InpHoldBars   = 8;                   // hold_bars
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

#define HORA_CIERRE_SESION 15
#define TOPE_BUSQUEDA      5000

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

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return(false);

   //--- Posicion dentro del rango de las ultimas sesion_bars barras.
   double hh[], ll[];
   if(CopyHigh(_Symbol, _Period, desp, InpSesionBars, hh) != InpSesionBars) return(false);
   if(CopyLow(_Symbol,  _Period, desp, InpSesionBars, ll) != InpSesionBars) return(false);
   double hi = hh[ArrayMaximum(hh)];
   double lo = ll[ArrayMinimum(ll)];
   double rango = hi - lo;
   if(rango <= 0.0)
      return(false);                       // replace(0.0, NaN) -> sin senal
   double pos = (cierre - lo) / rango;
   if(!(pos <= InpPctDebil))
      return(false);

   //--- Cierres de las rango_n+1 sesiones anteriores, de la mas reciente
   //--- a la mas vieja.
   int necesarios = InpRangoN + 1;
   double s[];
   ArrayResize(s, necesarios);
   int hallados = 0;
   for(int j = desp + 1; j <= desp + TOPE_BUSQUEDA && hallados < necesarios; j++)
     {
      datetime tj = iTime(_Symbol, _Period, j);
      if(tj == 0) break;
      MqlDateTime sj;
      TimeToStruct(tj, sj);
      if(sj.hour != HORA_CIERRE_SESION) continue;
      double cj = iClose(_Symbol, _Period, j);
      if(cj <= 0.0) break;
      s[hallados] = cj;
      hallados++;
     }
   if(hallados < necesarios)
      return(false);

   double prev = s[0];                      // sesion k-1
   double minimo = s[1];                    // sesiones k-2 .. k-(rango_n+1)
   for(int q = 2; q < necesarios; q++)
      if(s[q] < minimo) minimo = s[q];

   return(prev > minimo);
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
