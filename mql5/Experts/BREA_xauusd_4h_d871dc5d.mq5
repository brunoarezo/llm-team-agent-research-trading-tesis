//+------------------------------------------------------------------+
//| BREA_xauusd_4h_d871dc5d.mq5                                      |
//| Continuacion de ruptura de maximos de N barras en el oro con     |
//| filtro de tendencia larga y salida por trailing de Donchian.     |
//|                                                                  |
//| LOS CANALES SON DE CIERRES, NO DE MAXIMOS NI MINIMOS             |
//|   `prev_close.rolling(n_break).max()` y                          |
//|   `prev_close.rolling(n_exit).min()`: ambos sobre el CIERRE      |
//|   desplazado una barra. Usar iHigh/iLow daria otro canal.        |
//|                                                                  |
//| LOS CANALES EXCLUYEN LA BARRA QUE DECIDE                         |
//|   `close.shift(1)` antes del rolling: la ventana termina en la   |
//|   barra anterior. En el port empieza en el desplazamiento 2.     |
//|   La media de tendencia SI incluye la barra actual (empieza en   |
//|   el 1).                                                         |
//|                                                                  |
//| ENTRADAS Y SALIDAS SON MASCARAS PURAS                            |
//|   El fuente no lleva maquina de estados: 1.603 entradas crudas   |
//|   para 242 operaciones. Quien ignora una entrada con posicion    |
//|   abierta es el motor, y aqui el arnes.                          |
//|                                                                  |
//| NaN = SIN SENAL, POR TERMINO                                     |
//|   `(close < lower) | (close < sma)`: si el canal de salida aun   |
//|   no existe pero la media si, el segundo termino puede disparar  |
//|   solo. La entrada, en cambio, exige los dos terminos validos.   |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNBreak = 14;                 // n_break
input int      InpNTrend = 119;                // n_trend
input int      InpNExit  = 15;                 // n_exit
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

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

//--- Maximo y minimo de `n` CIERRES terminando en `desp`.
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

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double sup = 0.0, inf = 0.0, sma = 0.0;
   //--- Los canales empiezan en la barra 2: es el `shift(1)` del fuente.
   bool hay_sup = MaxCierres(2, InpNBreak, sup);
   bool hay_inf = MinCierres(2, InpNExit,  inf);
   bool hay_sma = Media(1, InpNTrend, sma);

   bool entrada = hay_sup && hay_sma && (c1 > sup) && (c1 > sma);
   bool salida  = (hay_inf && c1 < inf) || (hay_sma && c1 < sma);

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
