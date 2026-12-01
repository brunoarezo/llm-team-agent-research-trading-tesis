//+------------------------------------------------------------------+
//| CALE_sp500_4h_96cb6db6.mq5                                       |
//| Prima de tenencia por dia de la semana en el S&P 4h: compra al   |
//| cierre del jueves y salida al cierre del viernes, con stop de    |
//| ATR sobre el minimo.                                             |
//|                                                                  |
//| LA "HORA DE CIERRE" ES EL MAXIMO DE hour EN TODO EL ARCHIVO      |
//|   `last_session_hour = int(hour.max())`: una constante global   |
//|   calculada sobre el dataset entero, no un parametro. En la      |
//|   rejilla de 4h del S&P (0, 4, ..., 20) es 20, comprobado sobre  |
//|   el parquet remuestreado. Se fija como constante: el EA no      |
//|   puede mirar el archivo entero.                                 |
//|                                                                  |
//| EL STOP SE COMPARA CONTRA EL MINIMO DE LA BARRA, NO EL CIERRE    |
//|   `low[i] <= entry_price - stop_atr * entry_atr`, con <= y el    |
//|   ATR congelado en la entrada. Es de los pocos ports que miran   |
//|   iLow para decidir.                                             |
//|                                                                  |
//| LA BARRA DE SALIDA HACE continue                                 |
//|   Tras salir no se evalua la entrada en esa misma barra. Y con   |
//|   posicion abierta sin salida, la entrada tampoco se evalua.     |
//|   Equivale a if / else if.                                       |
//|                                                                  |
//| LA ENTRADA EXIGE SMA Y ATR VALIDOS y `close > sma` en la barra   |
//|   de las 20:00 del jueves.                                       |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpMaN     = 54;                    // ma_n
input int      InpAtrN    = 23;                    // atr_n
input double   InpStopAtr = 3.5061842907468246;    // stop_atr
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// hour.max() del dataset: la rejilla de 4h del S&P termina en las 20:00.
#define HORA_ULTIMA_SESION 20

CTesisArnes arnes;

bool   dentro = false;
double p_ent  = 0.0;
double a_ent  = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int DowDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return((st.day_of_week + 6) % 7);   // lunes 0, como pandas
  }

int HoraDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return(st.hour);
  }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   if(c1 <= 0.0 || l1 <= 0.0)
      return;

   int dow  = DowDe(1);
   int hora = HoraDe(1);
   bool cierre_jueves  = (dow == 3) && (hora == HORA_ULTIMA_SESION);
   bool cierre_viernes = (dow == 4) && (hora == HORA_ULTIMA_SESION);

   bool entrada = false, salida = false;

   if(dentro)
     {
      bool golpe = (l1 <= p_ent - InpStopAtr * a_ent);
      if(cierre_viernes || golpe)
        { salida = true; dentro = false; p_ent = 0.0; a_ent = 0.0; }
     }
   else if(cierre_jueves)
     {
      double sma = 0.0, atr = 0.0;
      bool hay_sma = Media(1, InpMaN, sma);
      bool hay_atr = AtrSimple(1, InpAtrN, atr);
      if(hay_sma && hay_atr && c1 > sma)
        {
         entrada = true; dentro = true;
         p_ent = c1; a_ent = atr;
        }
     }

   //--- Conflicto: 0 barras. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
