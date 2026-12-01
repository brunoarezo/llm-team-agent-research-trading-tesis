//+------------------------------------------------------------------+
//| VOLA_ndx_1h_5c989b21.mq5                                         |
//| Venta de prima de volatilidad en el Nasdaq: compra tras una      |
//| expansion bajista de rango (barra bajista con TR muy por encima  |
//| de su propia media) una vez que el volumen se normaliza.         |
//|                                                                  |
//| LA SEÑAL QUEDA "ARMADA" UNA SOLA BARRA, PERO EL ARMADO PUEDE      |
//| QUEDAR COLGADO SI LLEGA UNA POSICION DE POR MEDIO                 |
//|   El bucle de Python marca `pending_expansion_pos` en la barra de |
//|   expansion y lo consume (entrando o no) en la barra SIGUIENTE,   |
//|   pero solo si en ese momento NO hay posicion abierta. Si una     |
//|   entrada ocurre esa misma barra y la propia barra de entrada es  |
//|   TAMBIEN una expansion, el pending se sobreescribe y queda       |
//|   "congelado" mientras la posicion esta abierta (el bucle hace    |
//|   `continue` antes de poder resetearlo). Al cerrar la posicion,   |
//|   ese pending viejo se consume con el high de una barra que puede |
//|   ser muy anterior. Es una condicion de carrera real del fuente,  |
//|   no una lectura equivocada: se replica tal cual, con estado      |
//|   persistente entre barras (`g_pendiente`, `g_pendiente_high`).   |
//|                                                                  |
//| EL ATR Y EL VOLUMEN DE REFERENCIA VAN DESPLAZADOS, EL TR Y EL      |
//| VOLUMEN DE HOY NO                                                  |
//|   `atr_avg`/`vol_avg` son medias de atr_n barras `shift(1)`: se   |
//|   leen desde la barra 2. El TR y el volumen de HOY (barra 1) no   |
//|   se desplazan. Volumen es de tics (`iTickVolume`).                |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN    = 15;                   // atr_n
input double   InpKExp    = 1.39319281431334;     // k_exp
input int      InpHoldMax = 13;                   // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

// Estado de ejecucion real (igual al arnes) y estado de la "armadura"
// pendiente, que el fuente puede dejar colgada mientras hay posicion.
int    g_barras_en_posicion = 0;
double g_expansion_high      = 0.0;
bool   g_pendiente           = false;
double g_pendiente_high      = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- True Range de la barra `desp`.
bool RangoVerdadero(const int desp, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desp);
   double l = iLow(_Symbol, _Period, desp);
   double p = iClose(_Symbol, _Period, desp + 1);
   if(h <= 0.0 || p <= 0.0) return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
   return(true);
  }

//--- Media simple del True Range de `n` barras terminando en `desp`.
bool MediaTR(const int desp, const int n, double &salida)
  {
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, n, h)     != n) return(false);
   if(CopyLow(_Symbol,   _Period, desp, n, l)     != n) return(false);
   if(CopyClose(_Symbol, _Period, desp, n + 1, c) != n + 1) return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++)
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - c[k]), MathAbs(l[k] - c[k])));
   salida = suma / n;
   return(true);
  }

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += (double)v[k];
   salida = suma / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double o1 = iOpen(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double tr_hoy = 0.0, atr_avg = 0.0, vol_avg = 0.0;
   bool hay_tr  = RangoVerdadero(1, tr_hoy);
   bool hay_atr = MediaTR(2, InpAtrN, atr_avg);
   bool hay_va  = MediaVolumen(2, InpAtrN, vol_avg);

   bool bearish_expansion = hay_tr && hay_atr && (atr_avg > 0.0)
                             && ((tr_hoy / atr_avg) > InpKExp) && (c1 < o1);

   double vol_hoy = (double)iTickVolume(_Symbol, _Period, 1);
   bool hay_vr = hay_va && (vol_avg > 0.0);
   double vol_ratio = hay_vr ? (vol_hoy / vol_avg) : 0.0;

   bool entrada = false, salida = false;

   if(arnes.Abierto())
     {
      g_barras_en_posicion++;
      if((c1 > g_expansion_high) || (g_barras_en_posicion >= InpHoldMax))
         salida = true;
      // El fuente hace "continue" aqui: NO se toca g_pendiente esta barra.
     }
   else
     {
      if(g_pendiente)
        {
         if(hay_vr && vol_ratio < 1.0)
           {
            entrada = true;
            g_barras_en_posicion = 0;
            g_expansion_high = g_pendiente_high;
           }
         g_pendiente = false;
        }
      if(bearish_expansion)
        {
         g_pendiente = true;
         g_pendiente_high = h1;
        }
     }

   //--- Conflicto: 0 barras en el fuente. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
