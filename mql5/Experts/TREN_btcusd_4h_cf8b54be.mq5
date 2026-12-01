//+------------------------------------------------------------------+
//| TREN_btcusd_4h_cf8b54be.mq5                                      |
//| Momentum de serie temporal en btcusd 4h (cierre sobre el de      |
//| n_mom barras atras) con la volatilidad realizada fuera de su     |
//| cola alta. Sale por retroceso desde el maximo de cierres de la   |
//| posicion, normalizado por la volatilidad, o por momentum         |
//| negativo.                                                        |
//|                                                                  |
//| EL RANGO DE VOLATILIDAD CUENTA CON <, NO SE CUENTA A SI MISMO,   |
//| Y DIVIDE POR EL LARGO DE LA VENTANA CON LOS VACIOS               |
//|   `rolling(vol_lookback, min_periods=win_vol).apply(lambda x:    |
//|   (x < x[-1]).sum() / len(x), raw=True)`: con raw=True la        |
//|   ventana llega con sus NaN, y len(x) los cuenta. Al principio   |
//|   del dataset la ventana es parcial (i+1 barras). El port lleva  |
//|   un anillo de vol_lookback casillas con vacios incluidos:       |
//|   denominador = casillas ocupadas; hacen falta win_vol validas.  |
//|                                                                  |
//| LA VOLATILIDAD ES MUESTRAL (ddof=1) SOBRE LOG-RETORNOS           |
//|   win_vol retornos, win_vol + 1 cierres, a dos pasadas.          |
//|                                                                  |
//| ENTRADA CRUDA; SALIDA DE UN BUCLE CON SU PROPIO in_position      |
//|   `entries` no se filtra por posicion. El bucle del fuente entra |
//|   en su estado con `entries` y, estando dentro, actualiza el     |
//|   maximo de cierres ANTES de comparar: sale si cierre <          |
//|   max - k_atr * vol * max (vol de la barra actual, se omite si   |
//|   es NaN) o si cierre < cierre de n_mom barras atras. En la      |
//|   barra en que entra no evalua salida (if/else). Ese estado no   |
//|   es arnes.Abierto(): de ahi 51 barras con entrada y salida a la |
//|   vez (medido en Python), que el motor ignora: guarda.           |
//|                                                                  |
//| ESTADO QUE SE CALIENTA: el anillo y el bucle de salida.          |
//|   Reconstruir() repasa desde InpDesde hasta la barra 2. Una      |
//|   barra cuya ventana de cierres empieza antes de InpDesde        |
//|   empuja un vacio, como el NaN del inicio del dataset.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNMom        = 17;                    // n_mom
input int      InpWinVol      = 45;                    // win_vol
input double   InpPctVolMax   = 0.8186432891313261;    // pct_vol_max
input double   InpKAtr        = 3.419497002374763;     // k_atr
input int      InpVolLookback = 743;                   // vol_lookback
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

double   g_vol[];
int      g_n_vol      = 0;      // casillas ocupadas (vacios incluidos)
int      g_cur        = 0;      // proxima casilla a escribir
double   g_ultima_vol = 0.0;

bool     g_dentro     = false;  // in_position del bucle del fuente
double   g_max_cierre = 0.0;    // running_max_close
datetime g_ultima     = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Desviacion muestral de los InpWinVol log-retornos que terminan en
//--- `desp`. Falso si algun cierre necesario es anterior a InpDesde.
bool VolRealizada(const int desp, double &salida)
  {
   int n = InpWinVol;
   datetime t0 = iTime(_Symbol, _Period, desp + n);
   if(t0 <= 0 || t0 < InpDesde) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n + 1, c) != n + 1) return(false);
   double r[];
   ArrayResize(r, n);
   double suma = 0.0;
   for(int k = 0; k < n; k++)
     {
      if(c[k] <= 0.0 || c[k + 1] <= 0.0) return(false);
      r[k] = MathLog(c[k + 1] / c[k]);
      suma += r[k];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int k = 0; k < n; k++) acum += (r[k] - media) * (r[k] - media);
   salida = MathSqrt(acum / (n - 1));
   return(true);
  }

void Empujar(const int desp)
  {
   if(ArraySize(g_vol) != InpVolLookback)
      ArrayResize(g_vol, InpVolLookback);
   double v = 0.0;
   if(!VolRealizada(desp, v)) v = TESIS_VACIO;
   g_vol[g_cur] = v;
   g_cur = (g_cur + 1) % InpVolLookback;
   if(g_n_vol < InpVolLookback) g_n_vol++;
   g_ultima_vol = v;
  }

//--- (x < x[-1]).sum() / len(x) de la ultima volatilidad empujada.
bool RangoVol(double &salida)
  {
   double actual = g_ultima_vol;
   if(EsVacio(actual)) return(false);
   int validos = 0, menores = 0;
   for(int k = 0; k < g_n_vol; k++)
     {
      double v = g_vol[k];
      if(EsVacio(v)) continue;
      validos++;
      if(v < actual) menores++;
     }
   if(validos < InpWinVol) return(false);
   salida = (double)menores / g_n_vol;
   return(true);
  }

//--- Senal cruda de entrada de la barra `desp`, con el anillo ya
//--- actualizado para esa barra.
bool Entrada(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   double c_atras = iClose(_Symbol, _Period, desp + InpNMom);
   if(c <= 0.0 || c_atras <= 0.0) return(false);
   double rango = 0.0;
   if(!RangoVol(rango)) return(false);
   return((c > c_atras) && (rango < InpPctVolMax));
  }

//--- Un paso del bucle de salida del fuente. Verdadero si sale.
bool Paso(const int desp, const bool entrada)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(!g_dentro)
     {
      if(entrada)
        {
         g_dentro     = true;
         g_max_cierre = c;
        }
      return(false);
     }

   if(c > g_max_cierre)
      g_max_cierre = c;

   bool sale = false;
   double vol = g_ultima_vol;
   if(!EsVacio(vol))
     {
      double umbral = g_max_cierre - InpKAtr * vol * g_max_cierre;
      if(c < umbral) sale = true;
     }
   double c_atras = iClose(_Symbol, _Period, desp + InpNMom);
   if(c_atras > 0.0 && c < c_atras)
      sale = true;

   if(sale)
     {
      g_dentro     = false;
      g_max_cierre = 0.0;
     }
   return(sale);
  }

void Reconstruir(void)
  {
   g_n_vol = 0;
   g_cur   = 0;
   g_ultima_vol = TESIS_VACIO;
   g_dentro     = false;
   g_max_cierre = 0.0;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      Empujar(d);
      bool e = Entrada(d);
      Paso(d, e);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   Empujar(1);
   bool entrada = Entrada(1);          // cruda: se emite aunque haya posicion
   bool salida  = Paso(1, entrada);

   //--- Conflicto: 51 barras medidas en Python. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
