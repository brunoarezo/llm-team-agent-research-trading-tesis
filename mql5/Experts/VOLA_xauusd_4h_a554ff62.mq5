//+------------------------------------------------------------------+
//| VOLA_xauusd_4h_a554ff62.mq5                                      |
//| Port de "Venta de prima de volatilidad en el oro: compra tras    |
//| choque de rango con cierre en la mitad alta y contraccion        |
//| inmediata".                                                       |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA MASCARA DE SALIDAS ES LA UNION DE TODAS LAS ENTRADAS CRUDAS   |
//|   El fuente recorre `np.flatnonzero(entries)` y, POR CADA una,   |
//|   busca hacia adelante su barra de salida y la marca. Incluye    |
//|   las entradas que el motor ignora por estar ya en posicion: sus |
//|   salidas quedan encendidas igual.                                |
//|                                                                  |
//|   Eso no se porta con un solo estado. Hace falta una COLA de     |
//|   entradas pendientes, cada una con su referencia y su plazo, y  |
//|   en cada barra se resuelven las que vencen. Con hold_bars = 10  |
//|   nunca hay mas de diez vivas.                                    |
//|                                                                  |
//|   Portarlo con un unico "estoy dentro" perderia las salidas de   |
//|   las entradas solapadas y el emparejamiento se caeria.           |
//|                                                                  |
//| NINGUNA ENTRADA SALE EN SU PROPIA BARRA                           |
//|   El bucle interno va de `pos + 1` a `deadline`. Por eso la cola |
//|   se resuelve ANTES de mirar si hay entrada nueva en esta barra. |
//|                                                                  |
//| EL PLAZO SIEMPRE CIERRA                                           |
//|   Si no salta ninguna condicion, `exit_pos = deadline`. La       |
//|   salida por tiempo no es un caso raro: es el desenlace normal.  |
//|                                                                  |
//| LA REFERENCIA DEL CHOQUE ES EL MAXIMO DE LA BARRA ANTERIOR       |
//|   `shock_high_ref = high.shift(1)`, evaluado EN LA BARRA DE      |
//|   ENTRADA. Es el maximo de la barra del choque, no el de la      |
//|   barra que dispara.                                              |
//|                                                                  |
//| close_pos CON RANGO CERO VALE 0,5                                 |
//|   `rng.replace(0, np.nan)` y luego `fillna(0.5)`. Una barra      |
//|   plana no queda ni arriba ni abajo: queda en el medio, y con    |
//|   min_close_pos = 0,64 eso la descarta.                           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNVol        = 34;                   // ventana del rango medio (n_vol)
input double   InpKExp        = 2.342919794051665;    // multiplicador del choque (k_exp)
input int      InpHoldBars    = 10;                   // plazo de la salida (hold_bars)
input double   InpMinClosePos = 0.6424783558401932;   // posicion minima del cierre (min_close_pos)
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

#define MAX_PENDIENTES 64

CTesisArnes arnes;

// Cola de entradas crudas todavia sin resolver.
double pend_shock_high[MAX_PENDIENTES];
int    pend_restantes[MAX_PENDIENTES];
bool   pend_viva[MAX_PENDIENTES];

int OnInit()
  {
   for(int i = 0; i < MAX_PENDIENTES; i++) pend_viva[i] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| True Range de la barra `desplaz`.                                |
//+------------------------------------------------------------------+
bool TrDe(const int desplaz, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desplaz);
   double l = iLow(_Symbol, _Period, desplaz);
   double p = iClose(_Symbol, _Period, desplaz + 1);
   if(h == 0.0 || l == 0.0 || p == 0.0) return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
   return(true);
  }

//+------------------------------------------------------------------+
//| `true_range.rolling(n_vol).mean()` en la barra `desplaz`.        |
//+------------------------------------------------------------------+
bool RangoMedio(const int desplaz, double &salida)
  {
   int n = InpNVol + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);

   double suma = 0.0;
   for(int k = 1; k < n; k++)
     {
      double previo = c[k - 1];
      suma += MathMax(h[k] - l[k],
                      MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }
   salida = suma / InpNVol;
   return(true);
  }

//+------------------------------------------------------------------+
//| `shock_high_close` en la barra `desplaz`: choque de rango con el |
//| cierre en la mitad alta.                                          |
//+------------------------------------------------------------------+
bool ChoqueConCierreAlto(const int desplaz)
  {
   double tr, medio;
   if(!TrDe(desplaz, tr))        return(false);
   if(!RangoMedio(desplaz, medio)) return(false);
   if(!(tr > InpKExp * medio))   return(false);

   double h = iHigh(_Symbol, _Period, desplaz);
   double l = iLow(_Symbol, _Period, desplaz);
   double c = iClose(_Symbol, _Period, desplaz);
   double rng = h - l;
   // Rango cero -> NaN -> fillna(0.5).
   double pos = (rng == 0.0) ? 0.5 : (c - l) / rng;
   return(pos > InpMinClosePos);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double tr_actual, tr_previo, rango_medio_previo;
   bool hay_tr      = TrDe(1, tr_actual);
   bool hay_tr_prev = TrDe(2, tr_previo);
   // `reexpansion_level = k_exp * avg_range.shift(1)`.
   bool hay_reexp   = RangoMedio(2, rango_medio_previo);
   double reexp     = hay_reexp ? InpKExp * rango_medio_previo : 0.0;

   // --- 1) resolver la cola ANTES de mirar la entrada de esta barra -------
   bool salida = false;
   for(int i = 0; i < MAX_PENDIENTES; i++)
     {
      if(!pend_viva[i]) continue;

      pend_restantes[i]--;

      bool rompe_maximo = cierre > pend_shock_high[i];
      bool re_expande   = hay_reexp && hay_tr && tr_actual > reexp;

      if(rompe_maximo || re_expande || pend_restantes[i] <= 0)
        {
         salida = true;             // el plazo tambien cierra
         pend_viva[i] = false;
        }
     }

   // --- 2) entrada cruda de esta barra ------------------------------------
   bool contraccion = hay_tr && hay_tr_prev && tr_actual < tr_previo;
   double high_prev = iHigh(_Symbol, _Period, 2);
   bool bajo_maximo = high_prev != 0.0 && cierre < high_prev;

   bool entrada = ChoqueConCierreAlto(2) && contraccion && bajo_maximo;

   if(entrada)
      for(int i = 0; i < MAX_PENDIENTES; i++)
         if(!pend_viva[i])
           {
            pend_viva[i]       = true;
            pend_shock_high[i] = high_prev;
            pend_restantes[i]  = InpHoldBars;
            break;
           }

   // El motor descarta la barra que trae las dos.
   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
