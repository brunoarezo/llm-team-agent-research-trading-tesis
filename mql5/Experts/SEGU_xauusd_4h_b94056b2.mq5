//+------------------------------------------------------------------+
//| SEGU_xauusd_4h_b94056b2.mq5                                      |
//| Port de "Seguimiento de tendencia con ruptura de canal en el     |
//| oro".                                                             |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| AQUI EL ATR SI ES RECURSIVO, Y NO SE PUEDE CALCULAR POR VENTANA   |
//|   El fuente usa ewm(alpha=1/n, adjust=False), que es la recursion |
//|   de Wilder: y[i] = a*tr[i] + (1-a)*y[i-1], sembrada con el       |
//|   PRIMER true range de la serie. Con alpha = 1/19 el peso cae muy |
//|   despacio, asi que una ventana corta no lo aproxima: hay que     |
//|   arrastrar el estado. Tampoco sirve iATR, que ademas siembra con |
//|   una media simple del primer periodo.                            |
//|                                                                  |
//| EL PERCENTIL ES SOBRE EL ATR, NO SOBRE EL PRECIO                  |
//|   rolling(250, min_periods=50).quantile(p/100), con la            |
//|   interpolacion lineal de pandas. Con menos de 250 barras usa las |
//|   que haya, y por eso el buffer se llena progresivamente en vez   |
//|   de exigir 250 desde el principio: exigirlas se comeria las      |
//|   primeras operaciones y bajaria el emparejamiento sin que nada   |
//|   estuviera mal.                                                  |
//|                                                                  |
//| EL TRAILING ARRANCA EN EL CIERRE DE LA ENTRADA, NO EN SU MAXIMO   |
//|   max_desde_entrada = close[i], y despues max(.., close[i]): son  |
//|   CIERRES, no maximos, a diferencia de las otras de seguimiento.  |
//|                                                                  |
//| LA BARRA DE LA ENTRADA NO EVALUA LA SALIDA                        |
//|   El continue del fuente se la salta entera.                      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpCanalEntrada    = 48;                    // canal de ruptura
input int      InpCanalSalida     = 23;                    // canal de salida
input int      InpAtrPeriodo      = 19;                    // periodo del ATR de Wilder
input double   InpAtrPercentil    = 19.17324614613656;     // percentil de volatilidad
input double   InpAtrTrailingMult = 1.730472411469741;     // trailing en ATR
input string   InpSalida          = "trades_mt5.csv";
input datetime InpDesde           = D'2018.01.01';
input datetime InpHasta           = D'2026.05.09';

#define VENTANA_PERCENTIL 250
#define MIN_PERCENTIL      50
// Cota del arranque de la recursion. Con alpha = 1/19 el peso de la barra
// 1200 hacia atras es (18/19)^1200, por debajo de lo que un double distingue.
#define TOPE_SEMILLA     1200

CTesisArnes arnes;

bool   en_posicion    = false;
double maximo_cierres = 0.0;

// Estado del ATR recursivo y de la ventana del percentil.
bool   sembrado   = false;
double atr_actual = 0.0;
double anillo[VENTANA_PERCENTIL];
int    n_anillo = 0;
int    cursor   = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
void Empujar(const double v)
  {
   anillo[cursor] = v;
   cursor = (cursor + 1) % VENTANA_PERCENTIL;
   if(n_anillo < VENTANA_PERCENTIL) n_anillo++;
  }

double CuantilLineal(double &v[], const double q)
  {
   int n = ArraySize(v);
   ArraySort(v);
   double pos = q * (n - 1);
   int    bajo = (int)MathFloor(pos);
   if(bajo >= n - 1) return(v[n - 1]);
   return(v[bajo] + (pos - bajo) * (v[bajo + 1] - v[bajo]));
  }

//+------------------------------------------------------------------+
//| Arranca la recursion desde la barra mas antigua disponible, que   |
//| es donde empieza tambien la serie de pandas.                      |
//+------------------------------------------------------------------+
bool Sembrar()
  {
   int disponibles = Bars(_Symbol, _Period) - 1;   // sin contar la barra viva
   if(disponibles < InpAtrPeriodo + 1) return(false);
   int n = (int)MathMin(disponibles, TOPE_SEMILLA);

   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, 1, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, 1, n, c) != n) return(false);

   double alpha = 1.0 / InpAtrPeriodo;
   // La primera barra no tiene cierre anterior: su true range es high - low,
   // que es justo lo que hace el max(axis=1) de pandas saltandose los NaN.
   atr_actual = h[0] - l[0];
   for(int i = 1; i < n; i++)
     {
      double tr = MathMax(h[i] - l[i],
                          MathMax(MathAbs(h[i] - c[i-1]), MathAbs(l[i] - c[i-1])));
      atr_actual = alpha * tr + (1.0 - alpha) * atr_actual;
      // Solo entran en la ventana los ATR ya validos (min_periods del ewm).
      if(i >= InpAtrPeriodo - 1) Empujar(atr_actual);
     }
   sembrado = true;
   return(true);
  }

//+------------------------------------------------------------------+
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
      double alpha = 1.0 / InpAtrPeriodo;
      double alto = iHigh(_Symbol, _Period, 1);
      double bajo = iLow(_Symbol,  _Period, 1);
      double prev = iClose(_Symbol, _Period, 2);
      double tr = MathMax(alto - bajo,
                          MathMax(MathAbs(alto - prev), MathAbs(bajo - prev)));
      atr_actual = alpha * tr + (1.0 - alpha) * atr_actual;
      Empujar(atr_actual);
     }

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   // Umbral de volatilidad: percentil de los ATR de la ventana movil.
   bool hay_umbral = (n_anillo >= MIN_PERCENTIL);
   double umbral = 0.0;
   if(hay_umbral)
     {
      double v[];
      ArrayResize(v, n_anillo);
      for(int i = 0; i < n_anillo; i++) v[i] = anillo[i];
      umbral = CuantilLineal(v, InpAtrPercentil / 100.0);
     }

   // Canales, ambos EXCLUYENDO la barra que decide (shift de una barra).
   double h[], l[];
   bool hay_canal_e = (CopyHigh(_Symbol, _Period, 2, InpCanalEntrada, h) == InpCanalEntrada);
   bool hay_canal_s = (CopyLow(_Symbol,  _Period, 2, InpCanalSalida,  l) == InpCanalSalida);
   double canal_alto = hay_canal_e ? h[ArrayMaximum(h)] : 0.0;
   double canal_bajo = hay_canal_s ? l[ArrayMinimum(l)] : 0.0;

   bool senal_entrada = hay_canal_e && hay_umbral
                        && cierre > canal_alto
                        && atr_actual > umbral;

   bool entrada = false;
   bool salida  = false;

   if(!en_posicion && senal_entrada)
     {
      entrada = true;
      en_posicion = true;
      maximo_cierres = cierre;      // el trailing sigue CIERRES
     }
   else
      if(en_posicion)
        {
         if(cierre > maximo_cierres)
            maximo_cierres = cierre;
         bool por_trailing = cierre < (maximo_cierres - atr_actual * InpAtrTrailingMult);
         bool por_canal    = hay_canal_s && cierre < canal_bajo;
         if(por_trailing || por_canal)
           {
            salida = true;
            en_posicion = false;
            maximo_cierres = 0.0;
           }
        }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
