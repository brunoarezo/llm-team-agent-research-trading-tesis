//+------------------------------------------------------------------+
//| VOLA_xauusd_4h_d1924552.mq5                                      |
//| Ruptura de volatilidad del oro tras compresion de rango de      |
//| varios dias: compra el cierre por encima del maximo de cierres   |
//| de las ventana_compresion barras previas cuando la barra         |
//| anterior estaba comprimida; sale al perder el minimo de cierres  |
//| de las ventana_salida barras previas o a las hold_max barras.    |
//|                                                                  |
//| LA COMPRESION ES ATR CORTO / ATR LARGO, LOS DOS MEDIA SIMPLE     |
//|   `tr.rolling(n).mean()` con min_periods = n, no Wilder ni iATR. |
//|   El ratio se mide en la barra ANTERIOR: `compresion_activa`     |
//|   se desplaza con shift(1).fillna(0). Sin ATR largo el ratio es  |
//|   NaN, la comparacion da falso y no hay compresion.              |
//|   La primera barra de la historia vale H-L (TrVentana): importa  |
//|   porque la primera entrada de Python (barra 75) cae antes del   |
//|   arranque adelantado del tester y la ve Calentar().             |
//|                                                                  |
//| LOS DOS CANALES SON DE CIERRES, NO DE MAXIMOS Y MINIMOS          |
//|   `close.shift(1).rolling(n).max()` y `.min()`: cierres de las   |
//|   barras 2..n+1, sin la barra que decide.                        |
//|                                                                  |
//| MAQUINA DE ESTADOS if/else: 0 conflictos medidos en Python.      |
//| Estado propio (posicion, barras): Calentar() desde InpDesde.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVentanaCompresion = 6;                    // ventana_compresion
input int      InpVentanaLarga      = 67;                   // ventana_larga
input double   InpRatioCompresion   = 0.7280738056301217;   // ratio_compresion
input int      InpVentanaSalida     = 10;                   // ventana_salida
input int      InpHoldMax           = 25;                   // hold_max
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
//--- tr[n-1] la barra `desp`. Orden ASCENDENTE de Copy* sin
//--- ArraySetAsSeries (decisions/0165). La primera barra de la historia
//--- no tiene cierre previo y vale H-L, como en pandas.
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

//--- compresion_activa en la barra `desp`.
bool Compresion(const int desp)
  {
   double tr[];
   if(!TrVentana(desp, InpVentanaLarga, tr)) return(false);
   double suma_l = 0.0, suma_c = 0.0;
   for(int k = 0; k < InpVentanaLarga; k++) suma_l += tr[k];
   for(int k = InpVentanaLarga - InpVentanaCompresion; k < InpVentanaLarga; k++) suma_c += tr[k];
   double atr_largo = suma_l / InpVentanaLarga;
   double atr_corto = suma_c / InpVentanaCompresion;
   if(atr_largo == 0.0) return(false);
   return((atr_corto / atr_largo) < InpRatioCompresion);
  }

//--- Extremo de los `n` cierres que terminan en `desp + 1` (shift(1)).
bool CierresPrevios(const int desp, const int n, double &maximo, double &minimo)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp + 1, n, c) != n) return(false);
   maximo = c[ArrayMaximum(c)];
   minimo = c[ArrayMinimum(c)];
   return(true);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   if(!g_en_posicion)
     {
      double mx, mn;
      bool ruptura = CierresPrevios(desp, InpVentanaCompresion, mx, mn) && (c1 > mx);
      if(ruptura && Compresion(desp + 1))
        {
         entrada = true;
         g_en_posicion = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      double mx, mn;
      bool salida_rango = CierresPrevios(desp, InpVentanaSalida, mx, mn) && (c1 < mn);
      if(salida_rango || g_barras >= InpHoldMax)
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
   Print("VOLA_d1924552: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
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
