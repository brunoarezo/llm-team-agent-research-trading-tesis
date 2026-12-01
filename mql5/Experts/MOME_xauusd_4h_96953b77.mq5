//+------------------------------------------------------------------+
//| MOME_xauusd_4h_96953b77.mq5                                      |
//| Port de "Momentum time-series evaluado en cada barra con         |
//| confirmacion de doble horizonte en el oro".                       |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA ENTRADA PARECE UN FLANCO Y NO LO ES                           |
//|   El fuente escribe                                               |
//|                                                                  |
//|     prev    = estado_entrada.shift(1).fillna(False)               |
//|     entries = estado_entrada & (~prev)                            |
//|                                                                  |
//|   que se lee como "entrar solo en la transicion". No es lo que    |
//|   se ejecuto. `shift(1)` sobre una serie booleana la sube a       |
//|   dtype `object` —mete un NaN en la posicion 0— y `.fillna`      |
//|   no la baja de vuelta. Sobre `object`, `~` no niega: aplica el   |
//|   bitwise de Python sobre los bool, y da ~True = -2 y            |
//|   ~False = -1. Los dos son truthy, asi que pandas los colapsa a   |
//|   True y `~prev` vale True SIEMPRE.                               |
//|                                                                  |
//|   Medido sobre las barras 847-855: `prev` alterna y `~prev` es    |
//|   -2 o -1, y `entries` sale True en las nueve. El flanco nunca    |
//|   existio: `entries` es exactamente `estado_entrada`.             |
//|                                                                  |
//|   ASI QUE EL PORT NO IMPLEMENTA EL FLANCO. Replica lo que el      |
//|   motor ejecuto, que es lo unico contra lo que se puede           |
//|   emparejar. Portar la intencion dio 84,8% de emparejadas y       |
//|   62,3% de salidas: MT5 salia antes porque Python no podia salir  |
//|   en barras donde su `entries` seguia encendido.                   |
//|                                                                  |
//|   Ver decisions/0101. `INTR_usdchf_1h_032efbf9` escribe el mismo  |
//|   patron con `shift(1, fill_value=False)`, que SI conserva el     |
//|   dtype: alli el flanco es real y su port lo implementa.          |
//|                                                                  |
//| DURANTE EL CALENTAMIENTO LA SALIDA ESTA ACTIVA                   |
//|   `exits = (~cond_corto) | (close < sma_stop)`. En pandas un NaN |
//|   comparado da False, asi que `cond_corto` es False mientras     |
//|   falta historia y `~cond_corto` es TRUE. La salida esta         |
//|   encendida todo el calentamiento.                                |
//|                                                                  |
//|   No cambia nada mientras no hay posicion, pero si importa para  |
//|   la barra que trae entrada y salida a la vez, que el motor      |
//|   descarta entera. Por eso se replica en vez de "arreglarse".    |
//|                                                                  |
//| ROC ES UN COCIENTE CONTRA UNA BARRA CONCRETA, NO UNA MEDIA       |
//|   `close / close.shift(n) - 1`: hace falta el cierre de la barra |
//|   n posiciones atras, no un promedio de las ultimas n.           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCorto = 107;   // horizonte corto del momentum (n_corto)
input int      InpNLargo = 417;   // horizonte largo del momentum (n_largo)
input int      InpNStop  = 146;   // media que corta la posicion (n_stop)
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

//+------------------------------------------------------------------+
//| `close / close.shift(n) - 1` visto desde la barra `desplaz`.     |
//| Devuelve false si no hay historia: eso es el NaN de pandas, y    |
//| toda comparacion contra el da False.                              |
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
//| `cond_corto & cond_largo` en la barra `desplaz`.                 |
//| Sin dato, ambas son False en pandas, asi que el estado es falso. |
//+------------------------------------------------------------------+
bool EstadoEntrada(const int desplaz)
  {
   double roc_corto, roc_largo;
   if(!Roc(desplaz, InpNCorto, roc_corto)) return(false);
   if(!Roc(desplaz, InpNLargo, roc_largo)) return(false);
   return(roc_corto > 0.0 && roc_largo > 0.0);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   // NO es un flanco: ver la cabecera. `~prev` vale True siempre por el
   // dtype `object`, asi que `entries` colapsa a `estado_entrada`.
   bool entrada = EstadoEntrada(1);

   // `~cond_corto` es TRUE si falta historia, porque el NaN da False y se
   // niega. Se replica tal cual.
   double roc_corto;
   bool cond_corto = Roc(1, InpNCorto, roc_corto) && roc_corto > 0.0;

   double sma_stop;
   bool hay_stop = MediaCierres(1, InpNStop, sma_stop);

   bool salida = (!cond_corto) || (hay_stop && cierre < sma_stop);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
