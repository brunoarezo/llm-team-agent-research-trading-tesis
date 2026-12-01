//+------------------------------------------------------------------+
//| BREA_xauusd_4h_42efc99d.mq5                                      |
//| Ruptura del canal de Donchian de cierres en el oro 4h con salida |
//| por canal opuesto mas corto o por plazo.                         |
//|                                                                  |
//| LOS DOS CANALES SON DE CIERRES Y EXCLUYEN LA BARRA QUE DECIDE    |
//|   `close.shift(1).rolling(n, min_periods=n)`: ventanas de la     |
//|   barra 2 a la n+1. Con 90 barras de entrada, la primera senal   |
//|   posible es la 91.                                              |
//|                                                                  |
//| EL FUENTE COMPRUEBA `notna()` A MANO                             |
//|   `canal_alto_valid[i] and entries_raw_vals[i]`: sin canal no    |
//|   hay entrada ni salida. Equivale al `hay_*` del port.           |
//|                                                                  |
//| LAS DOS SENALES SALEN FILTRADAS POR EL ESTADO                    |
//|   `if not en_posicion / else`: 121 entradas, 121 operaciones.    |
//|   Conflictos medidos: 0. El plazo cuenta desde la barra          |
//|   siguiente a la entrada y sale con `>= max_hold`.               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 90;                  // donchian_n
input int      InpSalidaN   = 12;                  // salida_n
input int      InpMaxHold   = 61;                  // max_hold
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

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

   double canal_alto = 0.0, canal_bajo = 0.0;
   //--- Ambos canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxCierres(2, InpDonchianN, canal_alto);
   bool hay_bajo = MinCierres(2, InpSalidaN, canal_bajo);

   bool ruptura = hay_alto && cierre > canal_alto;
   bool quiebre = hay_bajo && cierre < canal_bajo;

   bool entrada = false, salida = false;
   if(!dentro)
     {
      if(ruptura)
        {
         entrada = true;
         dentro = true;
         barras = 0;
        }
     }
   else
     {
      barras++;
      if(quiebre || barras >= InpMaxHold)
        {
         salida = true;
         dentro = false;
         barras = 0;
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
