//+------------------------------------------------------------------+
//| CALE_audusd_1h_17eb0205.mq5                                      |
//| Prima de liquidez de la barra de fin de semana en el dolar       |
//| australiano: compra del vacio de viernes noche.                  |
//|                                                                  |
//| LA VENTANA ES UNA SOLA BARRA: VIERNES A LAS 21                   |
//|   `dow == 4 & hour == hora_entrada`, hora exacta sobre la marca  |
//|   de apertura de la barra. dayofweek de pandas cuenta lunes 0;   |
//|   el day_of_week de MQL5 cuenta domingo 0, de ahi el (d+6)%7.    |
//|                                                                  |
//| EL UMBRAL DE VOLUMEN ES UNA MEDIANA CON VENTANA QUE SE ENCOGE    |
//|   `rolling(298, min_periods=149).median()`: al principio de la   |
//|   serie la mediana existe con 149 barras o mas, sobre las que    |
//|   haya. El port pide min(298, barras disponibles) y exige al     |
//|   menos 298 // 2 = 149. Con cuenta par promedia los dos          |
//|   centrales. El volumen es el de tics.                           |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES if / elif                               |
//|   En la barra de salida NO se evalua la entrada, y en la de      |
//|   entrada no se evalua la salida. La entrada exige ATR(14)       |
//|   valido y positivo; el ATR de 14 es fijo, no parametro.         |
//|                                                                  |
//| EL STOP MIDE LA PERDIDA CONTRA EL ATR CONGELADO DE LA ENTRADA    |
//|   `(entry_price - close) > stop_k * entry_atr`, estricto. La     |
//|   salida por tiempo es `i >= i_entrada + hold_bars`, o sea       |
//|   barras_desde_entrada >= hold_bars.                             |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpUltimasN    = 5;                    // ultimas_n
input int      InpHoraEntrada = 21;                   // hora_entrada
input int      InpHoldBars    = 19;                   // hold_bars
input double   InpStopK       = 2.948453254387587;    // stop_k
input int      InpVolLookback = 298;                  // vol_lookback
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define ATR_FIJO 14

CTesisArnes arnes;

bool   dentro = false;
double p_ent  = 0.0;
double a_ent  = 0.0;
int    barras = 0;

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

//+------------------------------------------------------------------+
//| Mediana del volumen de tics de hasta InpVolLookback barras que    |
//| terminan en la 1, con al menos InpVolLookback/2 (min_periods).    |
//+------------------------------------------------------------------+
bool MedianaVolumen(double &salida)
  {
   int disponibles = Bars(_Symbol, _Period) - 1;   // sin la barra viva
   int n = (int)MathMin(disponibles, InpVolLookback);
   if(n < InpVolLookback / 2) return(false);
   long v[];
   if(CopyTickVolume(_Symbol, _Period, 1, n, v) != n) return(false);
   double d[];
   ArrayResize(d, n);
   for(int i = 0; i < n; i++) d[i] = (double)v[i];
   ArraySort(d);
   salida = (n % 2 == 1) ? d[n / 2] : 0.5 * (d[n / 2 - 1] + d[n / 2]);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      bool golpe  = (p_ent - c1) > (InpStopK * a_ent);
      bool tiempo = barras >= InpHoldBars;
      if(golpe || tiempo)
        { salida = true; dentro = false; p_ent = 0.0; a_ent = 0.0; barras = 0; }
     }
   else
     {
      //--- elif: solo se mira la entrada si no hay posicion.
      bool ventana = (DowDe(1) == 4) && (HoraDe(1) == InpHoraEntrada);
      if(ventana)
        {
         double c_n = iClose(_Symbol, _Period, 1 + InpUltimasN);
         bool hay_ret = (c_n > 0.0);
         double ret = hay_ret ? (c1 / c_n - 1.0) : 0.0;

         double mediana = 0.0, atr = 0.0;
         bool hay_med = MedianaVolumen(mediana);
         bool hay_atr = AtrSimple(1, ATR_FIJO, atr);
         double vol = (double)iTickVolume(_Symbol, _Period, 1);

         if(hay_ret && ret < 0.0 && hay_med && vol < mediana
            && hay_atr && atr > 0.0)
           {
            entrada = true; dentro = true;
            p_ent = c1; a_ent = atr; barras = 0;
           }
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
