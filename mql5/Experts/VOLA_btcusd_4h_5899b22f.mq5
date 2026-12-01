//+------------------------------------------------------------------+
//| VOLA_btcusd_4h_5899b22f.mq5                                      |
//| Ruptura de volatilidad del bitcoin tras compresion de rango      |
//| prolongada: compra la ruptura del canal de donchian_bars maximos |
//| cuando la barra anterior estaba comprimida; sale por ruptura     |
//| bajista del canal o a las hold_max barras.                       |
//|                                                                  |
//| EL PERCENTIL DEL ATR ES UN CONTEO ESTRICTO, NO rank(pct=True)    |
//|   El fuente aplica su propia funcion sobre lookback_bars+1 ATR:  |
//|   cuenta los lookback_bars PREVIOS estrictamente menores que el  |
//|   actual y divide por lookback_bars. La propia barra no cuenta   |
//|   y los empates no suman. Exige la ventana completa: los        |
//|   lookback_bars+1 ATR validos (min_periods = ventana).           |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, NO iATR                   |
//|   Y la primera barra de la historia vale H-L (max(axis=1) de     |
//|   pandas salta el NaN del cierre previo): TrVentana lo replica.  |
//|                                                                  |
//| LA COMPRESION VA DESPLAZADA UNA BARRA                            |
//|   `compression.shift(1)`: la barra 1 decide con la compresion    |
//|   medida en la barra 2. El canal de Donchian tambien va con      |
//|   shift(1): maximos y minimos de las barras 2..donchian_bars+1.  |
//|                                                                  |
//| MAQUINA DE ESTADOS if/else (en posicion, barras): 0 conflictos   |
//| entre entrada y salida medidos en Python. La guarda queda igual. |
//| Lleva estado propio: Calentar() sobre la historia desde InpDesde.|
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrBars             = 22;                    // atr_bars
input int      InpLookbackBars        = 141;                   // lookback_bars
input double   InpPercentilCompresion = 0.38217936770745364;   // percentil_compresion
input int      InpDonchianBars        = 8;                     // donchian_bars
input int      InpHoldMax             = 67;                    // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_posicion = false;
int  g_barras      = 0;
bool g_caliente    = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- True Range de `n` barras terminando en `desp`: tr[0] la mas vieja,
//--- tr[n-1] la barra `desp`. Copy* sin ArraySetAsSeries llena en orden
//--- ASCENDENTE (decisions/0165): c[k] es el cierre previo a h[k]/l[k]
//--- cuando se copian n+1 cierres. Si la mas vieja es la primera barra
//--- de la historia no hay cierre previo y vale H-L, como en pandas.
bool TrVentana(const int desp, const int n, double &tr[])
  {
   int total = Bars(_Symbol, _Period);
   if(desp + n > total) return(false);
   bool primera = (desp + n == total);
   int nc = primera ? n : n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, n,  h) != n)  return(false);
   if(CopyLow(_Symbol,   _Period, desp, n,  l) != n)  return(false);
   if(CopyClose(_Symbol, _Period, desp, nc, c) != nc) return(false);
   ArrayResize(tr, n);
   for(int k = 0; k < n; k++)
     {
      double rango = h[k] - l[k];
      if(primera && k == 0) { tr[k] = rango; continue; }
      double p = primera ? c[k - 1] : c[k];
      tr[k] = MathMax(rango, MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   return(true);
  }

//--- compression en la barra `desp`: percentil del ATR(desp) frente a
//--- los lookback_bars ATR anteriores < percentil_compresion. Sin datos
//--- suficientes es NaN y la comparacion da falso.
bool Compresion(const int desp)
  {
   int m = InpLookbackBars + InpAtrBars;      // TR necesarios
   double tr[];
   if(!TrVentana(desp, m, tr)) return(false);

   int na = InpLookbackBars + 1;
   double atr[];
   ArrayResize(atr, na);
   for(int j = 0; j < na; j++)
     {
      double suma = 0.0;
      for(int k = j; k < j + InpAtrBars; k++) suma += tr[k];
      atr[j] = suma / InpAtrBars;
     }
   double actual = atr[na - 1];
   int menores = 0;
   for(int j = 0; j < na - 1; j++)
      if(atr[j] < actual) menores++;
   double pct = (double)menores / (double)InpLookbackBars;
   return(pct < InpPercentilCompresion);
  }

//--- Canal de Donchian con shift(1): extremos de las `n` barras que
//--- terminan en `desp + 1`.
bool CanalDonchian(const int desp, const int n, double &alto, double &bajo)
  {
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp + 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,  _Period, desp + 1, n, l) != n) return(false);
   alto = h[ArrayMaximum(h)];
   bajo = l[ArrayMinimum(l)];
   return(true);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double alto = 0.0, bajo = 0.0;
   bool hay_canal = CanalDonchian(desp, InpDonchianBars, alto, bajo);
   bool breakout_up   = hay_canal && (c1 > alto);
   bool breakout_down = hay_canal && (c1 < bajo);

   if(!g_en_posicion)
     {
      //--- Compresion solo se mide si hay ruptura: la entrada es un AND.
      if(breakout_up && Compresion(desp + 1))
        {
         entrada = true;
         g_en_posicion = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if(breakout_down || g_barras >= InpHoldMax)
        {
         salida = true;
         g_en_posicion = false;
         g_barras = 0;
        }
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("VOLA_5899b22f: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
         g_en_posicion, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!Procesar(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras medidas en Python. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
