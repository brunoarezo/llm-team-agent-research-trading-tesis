//+------------------------------------------------------------------+
//| BREA_xauusd_4h_7390f321.mq5                                      |
//| Continuacion de ruptura de maximos de N cierres en el oro 4h con |
//| filtro de pendiente de la media larga y salida por canal corto.  |
//|                                                                  |
//| NO HAY MAQUINA DE ESTADOS: LAS DOS SENALES SON CRUDAS            |
//|   `entries = (close > entry_channel) & trend_positive` y         |
//|   `exits = close < exit_channel`, sin bucle ni plazo. 970        |
//|   entradas y 1.913 salidas para 158 operaciones: el motor las    |
//|   filtra solo. Conflictos medidos: 0 (un cierre no puede estar   |
//|   a la vez por encima del maximo de 39 y por debajo del minimo   |
//|   de 8 cierres previos).                                         |
//|                                                                  |
//| LA PENDIENTE COMPARA LA MEDIA CONSIGO MISMA `trend_slope` ATRAS  |
//|   `trend_ma > trend_ma.shift(trend_slope)`: la media de 100      |
//|   cierres que termina en la barra 1 contra la que termina en la  |
//|   barra 1 + trend_slope. Hacen falta 120 barras de historia.     |
//|                                                                  |
//| LOS CANALES SON DE CIERRES Y EXCLUYEN LA BARRA QUE DECIDE        |
//|   `close.shift(1).rolling(n)`: de la barra 2 a la n+1.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpEntryN     = 39;                  // entry_n
input int      InpExitN      = 8;                   // exit_n
input int      InpTrendN     = 100;                 // trend_n
input int      InpTrendSlope = 20;                  // trend_slope
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Maximo y minimo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   double canal_alto = 0.0, canal_bajo = 0.0, ma = 0.0, ma_ref = 0.0;
   //--- Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxCierres(2, InpEntryN, canal_alto);
   bool hay_bajo = MinCierres(2, InpExitN, canal_bajo);
   //--- La media termina en la barra 1; la de referencia, `trend_slope`
   //--- barras mas atras.
   bool hay_ma   = Media(1, InpTrendN, ma);
   bool hay_ref  = Media(1 + InpTrendSlope, InpTrendN, ma_ref);

   bool entrada = hay_alto && hay_ma && hay_ref
                  && cierre > canal_alto && ma > ma_ref;
   bool salida  = hay_bajo && cierre < canal_bajo;

   //--- Conflicto: 0 barras medidas. La guarda queda por si acaso.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
