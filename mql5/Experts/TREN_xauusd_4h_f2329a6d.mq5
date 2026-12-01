//+------------------------------------------------------------------+
//| TREN_xauusd_4h_f2329a6d.mq5                                      |
//| Donchian clasico en el oro 4h: ruptura del maximo de N barras    |
//| previas con el cierre sobre la media; salida por minimo de K     |
//| barras previas.                                                  |
//|                                                                  |
//| LAS DOS SENALES SON CRUDAS                                       |
//|   625 entradas y 819 salidas para 124 operaciones. No hay bucle  |
//|   ni estado: el motor filtra por posicion.                       |
//|                                                                  |
//| LOS CANALES EXCLUYEN LA BARRA QUE DECIDE, LA MEDIA NO            |
//|   `high.shift(1).rolling(entry_period)` y                        |
//|   `low.shift(1).rolling(exit_period)` empiezan en la barra 2;    |
//|   `close.rolling(ma_period).mean()` empieza en la barra 1 e      |
//|   incluye el cierre que se compara contra ella.                  |
//|                                                                  |
//| LA SALIDA NO MIRA LA MEDIA                                       |
//|   `exits = close < donchian_exit_low`, una sola condicion: el    |
//|   filtro de media solo interviene en la entrada.                 |
//|                                                                  |
//| LOS DOS CANALES SON DE high Y low, NO DE CIERRES                 |
//|   A diferencia de otras variantes de la familia, aqui la ruptura |
//|   se mide contra maximos y la salida contra minimos.             |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpEntryPeriod = 53;  // entry_period
input int      InpExitPeriod  = 9;   // exit_period
input int      InpMaPeriod    = 29;  // ma_period
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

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

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal_alto = 0.0, canal_bajo = 0.0, ma = 0.0;
   bool hay_alto = MaxAltos(2, InpEntryPeriod, canal_alto);
   bool hay_bajo = MinBajos(2, InpExitPeriod, canal_bajo);
   bool hay_ma   = Media(1, InpMaPeriod, ma);

   bool entrada = hay_alto && hay_ma && (c1 > canal_alto) && (c1 > ma);
   bool salida  = hay_bajo && (c1 < canal_bajo);

   //--- Conflicto: 0 barras. La guarda queda igual, por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
