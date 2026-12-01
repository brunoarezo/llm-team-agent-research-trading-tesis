//+------------------------------------------------------------------+
//| TREN_btcusd_4h_a9f7c06f.mq5                                      |
//| Ruptura del maximo de cierres de ventana_ruptura barras en       |
//| btcusd 4h con las medias en orden alcista (rapida sobre lenta).  |
//| Sale cuando el cierre perfora el minimo de cierres de las        |
//| barras_trailing barras anteriores.                               |
//|                                                                  |
//| LAS DOS VENTANAS DE ENTRADA/SALIDA EXCLUYEN LA BARRA QUE DECIDE  |
//|   `close.shift(1).rolling(n).max()/.min()`: terminan en desp+1.  |
//|   Las columnas sin shift de indicators() (max_ruptura,           |
//|   min_trailing) NO se usan en generate_signals.                  |
//|                                                                  |
//| LAS MEDIAS INCLUYEN LA BARRA QUE DECIDE (terminan en desp).      |
//|                                                                  |
//| SIN ESTADO PROPIO: no hace falta Calentar().                     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (medido en Python).  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVentanaRuptura = 20;    // ventana_ruptura
input int      InpVentanaRapida  = 36;    // ventana_rapida
input int      InpVentanaLenta   = 214;   // ventana_lenta
input int      InpBarrasTrailing = 9;     // barras_trailing
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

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

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cl = iClose(_Symbol, _Period, 1);
   if(cl <= 0.0)
      return;

   double max_previo = 0.0, min_previo = 0.0, rapida = 0.0, lenta = 0.0;
   bool hay_max    = MaxCierres(2, InpVentanaRuptura, max_previo);
   bool hay_min    = MinCierres(2, InpBarrasTrailing, min_previo);
   bool hay_rapida = Media(1, InpVentanaRapida, rapida);
   bool hay_lenta  = Media(1, InpVentanaLenta, lenta);

   bool entrada = hay_max && hay_rapida && hay_lenta
                  && (cl > max_previo) && (rapida > lenta);
   bool salida  = hay_min && (cl < min_previo);

   //--- Conflicto: 0 barras medidas en Python. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
