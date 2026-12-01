//+------------------------------------------------------------------+
//| TREN_xauusd_4h_297571fe.mq5                                      |
//| Port de "Seguimiento de tendencia con rebalanceo lento y filtro  |
//| de volatilidad en el oro".                                        |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LAS EMA SON RECURSIVAS PERO CON min_periods                       |
//|   `ewm(span=n, adjust=False, min_periods=n)`. pandas recursa     |
//|   desde la primera barra y DESPUES enmascara como NaN los        |
//|   primeros n-1 valores. O sea: el valor en la barra n no es el   |
//|   de una EMA que empieza ahi, es el de una que lleva n barras    |
//|   corriendo. Sembrar la recursion en la barra n daria otra serie.|
//|                                                                  |
//|   Se lleva incremental con un contador de barras vistas para     |
//|   saber cuando deja de ser NaN.                                   |
//|                                                                  |
//| EL 2.5 DEL STOP NO ES UN PARAMETRO                                |
//|   `(max_desde_entrada - close) > 2.5 * atr_actual`. No esta en   |
//|   PARAM_SPACE. Es la cuarta constante disfrazada de parametro    |
//|   que aparece en esta tanda, junto con el ATR de 20 barras.       |
//|                                                                  |
//| EL MAXIMO DEL TRAILING ES DE MAXIMOS, NO DE CIERRES               |
//|   `max_desde_entrada = high_vals[i]`, actualizado con `high`.    |
//|   Es la diferencia con BREA_xauusd_4h_90d2a388, que usa cierres. |
//|   Arranca en el maximo de la barra de ENTRADA.                    |
//|                                                                  |
//| `entries` SE DEVUELVE CRUDA                                       |
//|   3.290 entradas contra 319 salidas.                              |
//|                                                                  |
//| LOS RETORNOS DE LA VOLATILIDAD SON PORCENTUALES                   |
//|   `close.pct_change()`, no logaritmicos. Al reves que en         |
//|   TREN_xauusd_4h_f3b340b4, del mismo instrumento y timeframe.     |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpEmaRapida = 39;                 // span de la EMA rapida (ema_rapida)
input int      InpEmaLenta  = 222;                // span de la EMA lenta (ema_lenta)
input int      InpVolCorto  = 32;                 // ventana de vol corta (vol_lookback_corto)
input int      InpVolLargo  = 137;                // ventana de vol larga (vol_lookback_largo)
input double   InpVolRatio  = 1.043086717752671;  // umbral del ratio (vol_ratio_umbral)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

// Fijos del fuente, no parametros.
#define ATR_N        20
#define STOP_EN_ATR  2.5

CTesisArnes arnes;

double ema_rapida = 0.0, ema_lenta = 0.0;
long   barras_vistas = 0;
bool   siguiendo = false;
double maximo_desde_entrada = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Desviacion muestral de los retornos PORCENTUALES.                |
//+------------------------------------------------------------------+
bool VolDe(const int periodo, double &salida)
  {
   int n = periodo + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, 1, n, c) != n) return(false);

   double r[];
   ArrayResize(r, periodo);
   for(int k = 1; k < n; k++)
     {
      if(c[k - 1] == 0.0) return(false);
      r[k - 1] = c[k] / c[k - 1] - 1.0;
     }
   double m = 0.0;
   for(int i = 0; i < periodo; i++) m += r[i];
   m /= periodo;
   double s2 = 0.0;
   for(int i = 0; i < periodo; i++)
     {
      double d = r[i] - m;
      s2 += d * d;
     }
   salida = MathSqrt(s2 / (periodo - 1));
   return(true);
  }

bool MediaTr(const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, 1, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, 1, n, c) != n) return(false);
   double suma = 0.0;
   for(int k = 1; k < n; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double alto   = iHigh(_Symbol, _Period, 1);
   if(cierre == 0.0 || alto == 0.0)
      return;

   // EMA incremental. pandas recursa desde el principio y enmascara despues,
   // asi que el contador solo decide cuando el valor deja de ser NaN.
   barras_vistas++;
   if(barras_vistas == 1)
     {
      ema_rapida = cierre;
      ema_lenta  = cierre;
     }
   else
     {
      double ar = 2.0 / (InpEmaRapida + 1.0);
      double al = 2.0 / (InpEmaLenta  + 1.0);
      ema_rapida = ar * cierre + (1.0 - ar) * ema_rapida;
      ema_lenta  = al * cierre + (1.0 - al) * ema_lenta;
     }
   bool hay_rapida = barras_vistas >= InpEmaRapida;
   bool hay_lenta  = barras_vistas >= InpEmaLenta;

   double vol_corta, vol_larga, atr;
   bool hay_vc  = VolDe(InpVolCorto, vol_corta);
   bool hay_vl  = VolDe(InpVolLargo, vol_larga) && vol_larga != 0.0;
   bool hay_atr = MediaTr(ATR_N, atr);

   bool tendencia = hay_rapida && hay_lenta
                    && ema_rapida > ema_lenta
                    && cierre > ema_rapida
                    && cierre > ema_lenta;
   bool filtro_vol = hay_vc && hay_vl && (vol_corta / vol_larga) < InpVolRatio;

   // `entries` cruda.
   bool entrada = tendencia && filtro_vol;

   bool salida = false;

   if(!siguiendo)
     {
      if(entrada)
        {
         siguiendo = true;
         maximo_desde_entrada = alto;      // el MAXIMO de la barra, no el cierre
        }
     }
   else
     {
      if(alto > maximo_desde_entrada)
         maximo_desde_entrada = alto;

      bool sale_media = hay_rapida && cierre < ema_rapida;
      bool sale_atr   = hay_atr
                        && (maximo_desde_entrada - cierre) > STOP_EN_ATR * atr;

      if(sale_media || sale_atr)
        {
         salida = true;
         siguiendo = false;
         maximo_desde_entrada = 0.0;
        }
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
