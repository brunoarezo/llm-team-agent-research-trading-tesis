//+------------------------------------------------------------------+
//| TREN_xauusd_4h_d304ee6a.mq5                                      |
//| Seguimiento de tendencia del oro por momentum corto y largo      |
//| normalizado por ATR, con stop fijo en ATR desde la entrada.      |
//|                                                                  |
//| EL STOP SE CONGELA EN LA ENTRADA                                 |
//|   `stop_level = entry_close - stop_atr * atr` con el ATR de la   |
//|   barra de entrada. No es trailing: no se mueve nunca.           |
//|                                                                  |
//| LA SALIDA POR MOMENTUM ES `ret_corto < 0`, ESTRICTO              |
//|   `close - close.shift(n_corto) < 0`. Un retorno exactamente     |
//|   cero no cierra. La salida por stop es `close < stop_level`.    |
//|                                                                  |
//| EL MOMENTUM NORMALIZADO ES NaN CON ATR CERO                      |
//|   `atr.replace(0.0, nan)`: sin rango no hay entrada.             |
//|                                                                  |
//| EL "DIMENSIONAMIENTO POR VOLATILIDAD INVERSA" DEL NOMBRE NO      |
//|   EXISTE en el codigo: el motor abre al 100% de la equity.       |
//|                                                                  |
//| ENTRADAS FILTRADAS POR ESTADO (if/else): 0 conflictos.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNCorto    = 10;                  // n_corto
input int      InpNLargo    = 70;                  // n_largo
input int      InpNAtr      = 20;                  // n_atr
input double   InpUmbralMom = 0.8714535340251086;  // umbral_mom
input double   InpStopAtr   = 1.0743555742787638;  // stop_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool   dentro = false;
double stop_nivel = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- True Range de `n` barras terminando en `desp`, en orden cronologico.
//--- La primera barra de la serie no tiene cierre previo y vale H-L.
bool SerieTR(const int desp, const int n, double &tr[])
  {
   int total = Bars(_Symbol, _Period);
   if(n <= 0 || desp + n > total) return(false);
   bool hay_previo = (desp + n < total);
   int cnt = hay_previo ? n + 1 : n;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, cnt, h) != cnt) return(false);
   if(CopyLow(_Symbol,   _Period, desp, cnt, l) != cnt) return(false);
   if(CopyClose(_Symbol, _Period, desp, cnt, c) != cnt) return(false);
   ArrayResize(tr, n);
   int off = hay_previo ? 1 : 0;
   for(int k = 0; k < n; k++)
     {
      int j = k + off;
      double rango = h[j] - l[j];
      if(j == 0) { tr[k] = rango; continue; }
      double p = c[j - 1];
      tr[k] = MathMax(rango, MathMax(MathAbs(h[j] - p), MathAbs(l[j] - p)));
     }
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrMediaSimple(const int desp, const int n, double &salida)
  {
   double tr[];
   if(!SerieTR(desp, n, tr)) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += tr[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double atr = 0.0;
   bool hay_atr = AtrMediaSimple(1, InpNAtr, atr);

   double c_corto = iClose(_Symbol, _Period, 1 + InpNCorto);
   double c_largo = iClose(_Symbol, _Period, 1 + InpNLargo);
   bool hay_rc = (c_corto > 0.0);
   bool hay_rl = (c_largo > 0.0);
   double ret_corto = hay_rc ? (c1 - c_corto) : 0.0;
   double ret_largo = hay_rl ? (c1 - c_largo) : 0.0;

   //--- `atr.replace(0.0, nan)`: con ATR cero el momentum normalizado es NaN.
   bool hay_mom = hay_rc && hay_atr && (atr != 0.0);
   double mom_norm = hay_mom ? ret_corto / atr : 0.0;

   bool cruda = hay_rc && hay_rl && hay_mom
                && ret_corto > 0.0
                && ret_largo > 0.0
                && mom_norm > InpUmbralMom;

   bool entrada = false, salida = false;
   if(dentro)
     {
      bool sale = false;
      if(hay_rc && ret_corto < 0.0) sale = true;
      if(c1 < stop_nivel)           sale = true;
      if(sale)
        { salida = true; dentro = false; stop_nivel = -DBL_MAX; }
     }
   else
     {
      if(cruda && hay_atr)
        { entrada = true; dentro = true; stop_nivel = c1 - InpStopAtr * atr; }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
