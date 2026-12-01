//+------------------------------------------------------------------+
//| MEAN_sp500_2h_944b750e.mq5                                       |
//| Reversion del cierre extremo del sp500 en 2h: compra cuando el   |
//| cierre perfora la banda inferior de la media movil y la barra    |
//| cae en uno de los dias habilitados; suelta al recuperar la media |
//| o al agotarse el plazo.                                          |
//|                                                                  |
//| LA SIGMA ES POBLACIONAL (ddof = 0)                               |
//|   `close.rolling(ma_n, min_periods=ma_n).std(ddof=0)`: divide    |
//|   por ma_n, no por ma_n - 1. El `std()` por defecto de pandas es |
//|   muestral, pero aqui el fuente lo pide explicito. Con ma_n = 26 |
//|   la diferencia entre las dos es del 2% de la banda y mueve      |
//|   senales, asi que no es un detalle.                             |
//|                                                                  |
//| dias_mask NO ES UN DIA: ES UN INDICE DE SUBCONJUNTO              |
//|   El fuente lo traduce por una tabla de 7 conjuntos de dias con  |
//|   `int(round(dias_mask)) % 7`. El valor aprobado, 0, habilita    |
//|   SOLO el lunes. La tabla va entera para que el input siga       |
//|   siendo el parametro y no un dia codificado a mano.             |
//|                                                                  |
//| EL LUNES DE pandas ES 0, EL DOMINGO DE MqlDateTime ES 0          |
//|   `df.index.dayofweek` cuenta lunes = 0; `MqlDateTime.          |
//|   day_of_week` cuenta domingo = 0. La conversion es              |
//|   (day_of_week + 6) % 7.                                         |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick. Calentar() repasa por EvaluarBarra las barras de       |
//|   [InpDesde, barra 1) sin operar. El if/else del fuente impide   |
//|   entrada y salida en la misma barra: 0 conflictos en el `.md`.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaN     = 26;                  // ma_n
input double   InpK       = 0.5407759336268262;  // k
input int      InpHoldMax = 24;                  // hold_max
input int      InpDiasMask = 0;                  // dias_mask
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- _DIAS_SETS del fuente como mapa de bits sobre el dia de pandas
//--- (bit 0 = lunes ... bit 4 = viernes).
int MascaraDias(void)
  {
   int tabla[7] = {1, 8, 9, 11, 25, 15, 31};
   //  0:{0}  1:{3}  2:{0,3}  3:{0,1,3}  4:{0,3,4}  5:{0,1,2,3}  6:{0,1,2,3,4}
   int idx = InpDiasMask % 7;
   if(idx < 0)
      idx += 7;
   return(tabla[idx]);
  }

//--- Media y sigma poblacional de los InpMaN cierres que terminan en `desp`.
bool Banda(const int desp, double &ma, double &inferior)
  {
   ma = 0.0; inferior = 0.0;
   if(InpMaN < 1)
      return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, InpMaN, c) != InpMaN)
      return(false);
   double suma = 0.0;
   for(int k = 0; k < InpMaN; k++)
      suma += c[k];
   ma = suma / InpMaN;
   double acum = 0.0;
   for(int k = 0; k < InpMaN; k++)
     {
      double d = c[k] - ma;
      acum += d * d;
     }
   double sigma = MathSqrt(acum / InpMaN);        // ddof = 0
   inferior = ma - InpK * sigma;
   return(true);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return;

   double ma = 0.0, inferior = 0.0;
   bool hay_ma = Banda(desp, ma, inferior);

   if(!g_en_pos)
     {
      if(!hay_ma)
         return;                                   // valid = ma.notna() & banda.notna()
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0)
         return;
      MqlDateTime st;
      TimeToStruct(t, st);
      int dow = (st.day_of_week + 6) % 7;           // domingo = 0 -> lunes = 0
      bool dia_activo = ((MascaraDias() & (1 << dow)) != 0);
      if(cierre < inferior && dia_activo)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      bool por_ma     = hay_ma && (cierre >= ma);
      bool por_tiempo = (g_barras >= InpHoldMax);
      if(por_ma || por_tiempo)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
  }

//--- Barras cerradas de [InpDesde, barra 1), de la mas vieja a la mas
//--- nueva, solo para formar el estado: aqui no se opera.
void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
      repasadas++;
     }
   Print("MEAN_944b750e: calentamiento sobre ", repasadas, " barras previas (dentro=",
         g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_calentado)
     {
      Calentar();
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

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
