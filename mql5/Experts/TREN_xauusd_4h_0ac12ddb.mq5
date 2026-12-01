//+------------------------------------------------------------------+
//| TREN_xauusd_4h_0ac12ddb.mq5                                      |
//| Ruptura del maximo de CIERRES de donchian_n barras en el oro 4h  |
//| con la media larga en pendiente positiva; salida por canal corto |
//| de cierres o por plazo maximo.                                   |
//|                                                                  |
//| LOS CANALES SON DE CIERRES, NO DE MAXIMOS NI DE MINIMOS          |
//|   `close.shift(1).rolling(donchian_n).max()` y la simetrica con  |
//|   `.min()` para la salida: las dos ventanas se leen sobre el     |
//|   CIERRE y empiezan en la barra 2. Usar high/low daria otro      |
//|   canal y otras rupturas.                                        |
//|                                                                  |
//| LA PENDIENTE ES LA MEDIA MENOS SU VALOR slope_lag ATRAS          |
//|   `ma - ma.shift(slope_lag)`, estricto (`> 0`). La media atrasada|
//|   se recalcula como la misma media terminando en la barra        |
//|   1+slope_lag: pandas no tiene nada mas que eso.                 |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN DE LA MISMA MAQUINA DE ESTADOS            |
//|   El bucle es un if/else sobre `in_position`: en la barra de     |
//|   entrada NO se evalua la salida y tras salir no se reentra.     |
//|   0 conflictos, pero la guarda queda igual.                      |
//|                                                                  |
//| EL PLAZO CUENTA BARRAS EN POSICION                               |
//|   `bars_held` arranca en 0 en la entrada, se incrementa ANTES de |
//|   comprobar la salida y sale con `>=`: con hold_max=104 la       |
//|   salida por tiempo cae 104 barras despues de la entrada.        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 45;   // donchian_n
input int      InpMaN       = 56;   // ma_n
input int      InpSlopeLag  = 18;   // slope_lag
input int      InpExitN     = 9;    // exit_n
input int      InpHoldMax   = 104;  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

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

   double tope = 0.0, ma = 0.0, ma_prev = 0.0, suelo = 0.0;
   bool hay_tope  = MaxCierres(2, InpDonchianN, tope);
   bool hay_ma    = Media(1, InpMaN, ma);
   bool hay_prev  = Media(1 + InpSlopeLag, InpMaN, ma_prev);
   bool hay_suelo = MinCierres(2, InpExitN, suelo);

   bool cruda = hay_tope && hay_ma && hay_prev
                && (c1 > tope) && ((ma - ma_prev) > 0.0);

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      bool canal = hay_suelo && (c1 < suelo);
      if(canal || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }
   else
     {
      if(cruda)
        { entrada = true; dentro = true; barras = 0; }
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
