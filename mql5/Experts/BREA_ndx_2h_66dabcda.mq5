//+------------------------------------------------------------------+
//| BREA_ndx_2h_66dabcda.mq5                                         |
//| Ruptura del maximo de N barras en el Nasdaq 2h con confirmacion  |
//| de volumen y salida por objetivo en ATR o por plazo.             |
//|                                                                  |
//| EL CANAL ES DE MAXIMOS Y EXCLUYE LA BARRA; EL VOLUMEN NO         |
//|   `high.shift(1).rolling(donchian_n).max()`: barras 2 a n+1.     |
//|   `volume.rolling(50).mean()` NO lleva shift: la media de 50     |
//|   INCLUYE la barra que decide, y el 50 esta fijo en el fuente.   |
//|   `volume_ratio = volume / vol_ma50`, volumen de tics.           |
//|                                                                  |
//| EL ATR ES DE 14 FIJO, MEDIA SIMPLE, Y SE CONGELA EN LA ENTRADA   |
//|   `entry_atr = atr_vals[i]`: el objetivo es                      |
//|   `entry_price + tp_atr * entry_atr` con el cierre y el ATR de   |
//|   la barra de entrada, y no se mueve. Se compara con `>=`.       |
//|                                                                  |
//| LA ENTRADA EXIGE ATR NO NULO AUNQUE NO LO USE PARA ENTRAR        |
//|   `not np.isnan(atr_vals[i])`: sin ATR no hay entrada, aunque la |
//|   ruptura y el volumen esten.                                    |
//|                                                                  |
//| Las dos senales salen filtradas por el estado (`if/else`): 220   |
//| entradas, 220 operaciones. Conflictos medidos: 0.                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 60;                  // donchian_n
input double   InpVolMult   = 1.5398096653860276;  // vol_mult
input double   InpTpAtr     = 3.693985413378721;   // tp_atr
input int      InpHoldMax   = 19;                  // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define VOL_MA_N 50
#define ATR_FIJO 14

CTesisArnes arnes;

bool   dentro  = false;
int    barras  = 0;
double p_ent   = 0.0;
double atr_ent = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo de `n` maximos terminando en `desp`.
bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE de `n` barras terminando en `desp`. Necesita una
//--- barra extra para el cierre previo del primer rango.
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

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;
   double volumen = (double)iVolume(_Symbol, _Period, 1);

   double canal_alto = 0.0, vol_ma = 0.0, atr = 0.0;
   //--- El canal EXCLUYE la barra que decide: empieza en la 2.
   bool hay_alto = MaxAltos(2, InpDonchianN, canal_alto);
   //--- La media de volumen y el ATR la INCLUYEN: empiezan en la 1.
   bool hay_vol  = MediaVolumen(1, VOL_MA_N, vol_ma);
   bool hay_atr  = AtrSimple(1, ATR_FIJO, atr);

   //--- `volume / vol_ma50 > vol_mult`. Con media cero pandas da inf (o
   //--- NaN si el volumen tambien es cero): se replica ese borde.
   bool vol_ok = false;
   if(hay_vol)
     {
      if(vol_ma > 0.0)      vol_ok = (volumen / vol_ma) > InpVolMult;
      else if(volumen > 0.0) vol_ok = true;
     }

   bool cond_entrada = hay_alto && hay_atr && cierre > canal_alto && vol_ok;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(cond_entrada)
        {
         entrada = true;
         dentro  = true;
         p_ent   = cierre;
         atr_ent = atr;
         barras  = 0;
        }
     }
   else
     {
      barras++;
      double objetivo = p_ent + InpTpAtr * atr_ent;
      if(cierre >= objetivo || barras >= InpHoldMax)
        {
         salida = true;
         dentro = false;
        }
     }

   //--- Conflicto: 0 barras medidas; con if/else no puede haberlo.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
