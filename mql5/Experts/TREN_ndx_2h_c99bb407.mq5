//+------------------------------------------------------------------+
//| TREN_ndx_2h_c99bb407.mq5                                         |
//| Port de "Momentum de horizonte medio en el Nasdaq evaluado en    |
//| cada barra con filtro de drawdown reciente acotado".              |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| `valid` APAGA LAS DOS MASCARAS, NO SOLO LA ENTRADA               |
//|   `exits = valid & ((ret_n <= 0) | (close < ma_n))`. Durante el  |
//|   calentamiento la salida esta APAGADA, al reves que en          |
//|   MOME_xauusd_4h_96953b77, donde `~cond_corto` la dejaba         |
//|   encendida. La diferencia esta en que aqui el fuente declara    |
//|   `valid` explicitamente y alli no.                               |
//|                                                                  |
//|   Se replica: sin los tres indicadores no hay ni entrada ni      |
//|   salida.                                                         |
//|                                                                  |
//| NINGUNA VENTANA LLEVA shift: TODAS INCLUYEN LA BARRA QUE DECIDE  |
//|   `ma_n` y `max_n` son `close.rolling(n)` sin desplazar, asi que |
//|   empiezan en la barra 1. Es lo contrario de los canales de      |
//|   Donchian de esta familia, que si desplazan.                     |
//|                                                                  |
//| EL DRAWDOWN SE MIDE CONTRA EL MAXIMO DE LA MISMA VENTANA         |
//|   `(max_n - close) / max_n` con `max_n` de n_mom barras, la      |
//|   misma longitud del momentum. No es un maximo historico.         |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNMom   = 37;                   // horizonte del momentum (n_mom)
input int      InpNMa    = 38;                   // media del filtro (n_ma)
input double   InpDdMax  = 0.1837839080120627;   // drawdown maximo tolerado (dd_max)
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

bool MaxCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//+------------------------------------------------------------------+
//| `close / close.shift(n) - 1` visto desde la barra `desplaz`.     |
//+------------------------------------------------------------------+
bool Roc(const int desplaz, const int n, double &salida)
  {
   double actual   = iClose(_Symbol, _Period, desplaz);
   double anterior = iClose(_Symbol, _Period, desplaz + n);
   if(actual == 0.0 || anterior == 0.0)
      return(false);
   salida = actual / anterior - 1.0;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double ret_n, ma_n, max_n;
   bool hay_ret = Roc(1, InpNMom, ret_n);
   // Sin shift: las dos ventanas INCLUYEN la barra que decide.
   bool hay_ma  = MediaCierres(1, InpNMa, ma_n);
   bool hay_max = MaxCierres(1, InpNMom, max_n) && max_n != 0.0;

   // `valid = ret_n.notna() & ma_n.notna() & dd_from_max.notna()`.
   bool valido = hay_ret && hay_ma && hay_max;
   if(!valido)
      return;   // sin `valid` no hay ni entrada ni salida

   double dd_from_max = (max_n - cierre) / max_n;

   bool entrada = ret_n > 0.0 && cierre > ma_n && dd_from_max < InpDdMax;
   bool salida  = ret_n <= 0.0 || cierre < ma_n;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
