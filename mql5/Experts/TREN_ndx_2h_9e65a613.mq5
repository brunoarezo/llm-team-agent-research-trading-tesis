//+------------------------------------------------------------------+
//| TREN_ndx_2h_9e65a613.mq5                                         |
//| Continuacion de tendencia del Nasdaq: compra la ruptura de       |
//| cierres tras una contraccion de volatilidad dentro de tendencia  |
//| alcista con pendiente positiva.                                  |
//|                                                                  |
//| EL ATR ES RECURSIVO (adjust=False) Y SE ARRASTRA DESDE EL ORIGEN |
//|   `tr.ewm(alpha=1/atr_n, min_periods=atr_n, adjust=False)`: la   |
//|   recursion de Wilder sembrada con el PRIMER true range de la    |
//|   serie (high - low, sin cierre previo). No es la media simple   |
//|   de los otros ports ni el EwmMedia con adjust=True del include: |
//|   se reconstruye desde la barra mas antigua en la primera        |
//|   llamada, como en SEGU_xauusd_4h_b94056b2, y despues se         |
//|   actualiza barra a barra. Vale desde la observacion atr_n.      |
//|                                                                  |
//| LA MEDIANA ES DE 5*atr_n ATRs VALIDOS                            |
//|   `atr.rolling(5 * atr_n).median()` con min_periods implicito:   |
//|   las posiciones NaN del ewm no cuentan, asi que la mediana      |
//|   existe cuando hay 5*atr_n ATRs validos seguidos. 35 es impar:  |
//|   el elemento central.                                           |
//|                                                                  |
//| LA PENDIENTE COMPARA LA MEDIA CON ELLA MISMA trend_n//2 ATRAS    |
//|   `sma_trend.shift(trend_n // 2)`: 30 barras con trend_n = 61.   |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS; LA SALIDA SALE DE LA MAQUINA DE ESTADOS |
//|   `entries` se devuelve sin filtrar (447 senales para 151        |
//|   operaciones). El bucle guarda el ATR de entrada y sale si el   |
//|   ATR supera 1,8 veces ese valor, si el cierre pierde la media o |
//|   a las hold_max barras (`i - entry_idx`: la siguiente vale 1).  |
//|   Con `else`, la barra que sale no vuelve a entrar en el estado  |
//|   interno aunque la senal cruda este encendida.                  |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpTrendN    = 61;                  // trend_n
input int      InpAtrN      = 7;                   // atr_n
input double   InpSqueezeQ  = 0.7756521174282659;  // squeeze_q
input int      InpBreakoutN = 17;                  // breakout_n
input int      InpHoldMax   = 32;                  // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define EXPANSION_ATR 1.8
// Cota del arranque de la recursion. Con alpha = 1/7 el peso de la barra
// 1200 hacia atras es (6/7)^1200, por debajo de lo que un double distingue.
#define TOPE_SEMILLA  1200

CTesisArnes arnes;

//--- Estado del ATR recursivo y de la ventana de la mediana.
bool   sembrado   = false;
double atr_actual = 0.0;
int    n_vistos   = 0;          // observaciones consumidas por el ewm
double anillo[];
int    ventana_med = 0;
int    n_anillo    = 0;
int    cursor      = 0;

//--- Estado de la posicion segun el fuente.
bool   dentro       = false;
int    barras       = 0;
double atr_entrada  = 0.0;
bool   atr_entr_ok  = false;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   ventana_med = 5 * InpAtrN;
   ArrayResize(anillo, ventana_med);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

void Empujar(const double v)
  {
   anillo[cursor] = v;
   cursor = (cursor + 1) % ventana_med;
   if(n_anillo < ventana_med) n_anillo++;
  }

//--- Consume un true range en la recursion y guarda el ATR si ya es valido.
void ConsumirTr(const double tr)
  {
   double alpha = 1.0 / InpAtrN;
   if(n_vistos == 0)
      atr_actual = tr;
   else
      atr_actual = alpha * tr + (1.0 - alpha) * atr_actual;
   n_vistos++;
   if(n_vistos >= InpAtrN)
      Empujar(atr_actual);
  }

//--- Arranca la recursion desde la barra mas antigua disponible, que es
//--- donde empieza tambien la serie de pandas.
bool Sembrar()
  {
   int disponibles = Bars(_Symbol, _Period) - 1;   // sin contar la barra viva
   if(disponibles < 1) return(false);
   int n = (int)MathMin(disponibles, TOPE_SEMILLA);

   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, 1, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, 1, n, c) != n) return(false);

   // La primera barra no tiene cierre anterior: su true range es high - low.
   ConsumirTr(h[0] - l[0]);
   for(int i = 1; i < n; i++)
      ConsumirTr(MathMax(h[i] - l[i],
                         MathMax(MathAbs(h[i] - c[i-1]), MathAbs(l[i] - c[i-1]))));
   sembrado = true;
   return(true);
  }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MedianaAnillo(double &salida)
  {
   if(n_anillo < ventana_med) return(false);
   double v[];
   ArrayResize(v, n_anillo);
   for(int i = 0; i < n_anillo; i++) v[i] = anillo[i];
   ArraySort(v);
   int n = n_anillo;
   salida = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!sembrado)
     {
      if(!Sembrar())
         return;
     }
   else
     {
      double alto = iHigh(_Symbol, _Period, 1);
      double bajo = iLow(_Symbol,  _Period, 1);
      double prev = iClose(_Symbol, _Period, 2);
      double tr = alto - bajo;
      if(prev > 0.0)
         tr = MathMax(tr, MathMax(MathAbs(alto - prev), MathAbs(bajo - prev)));
      ConsumirTr(tr);
     }

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double sma = 0.0, sma_lag = 0.0, hi = 0.0, mediana = 0.0;
   bool hay_sma = Media(1, InpTrendN, sma);
   bool hay_lag = Media(1 + InpTrendN / 2, InpTrendN, sma_lag);
   bool hay_hi  = MaxCierres(1, InpBreakoutN, hi);
   bool hay_med = MedianaAnillo(mediana);
   bool atr_ok  = (n_vistos >= InpAtrN);

   //--- `valid` exige media, media desplazada y mediana.
   bool valido = hay_sma && hay_lag && hay_med;

   bool uptrend  = valido && (cierre > sma) && (sma > sma_lag);
   bool squeeze  = valido && atr_ok && (atr_actual < InpSqueezeQ * mediana);
   bool breakout = hay_hi && (cierre >= hi);
   bool entrada  = uptrend && squeeze && breakout;

   bool salida = false;
   if(dentro)
     {
      barras++;
      bool trend_break = hay_sma && (cierre < sma);
      bool atr_expand  = atr_ok && atr_entr_ok && (atr_actual > EXPANSION_ATR * atr_entrada);
      bool time_stop   = barras >= InpHoldMax;
      if(trend_break || atr_expand || time_stop)
        { salida = true; dentro = false; barras = 0; atr_entr_ok = false; }
     }
   else if(entrada)
     {
      dentro = true; barras = 0;
      atr_entrada = atr_actual; atr_entr_ok = atr_ok;
     }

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
