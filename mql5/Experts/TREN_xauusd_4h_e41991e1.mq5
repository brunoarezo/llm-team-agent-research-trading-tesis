//+------------------------------------------------------------------+
//| TREN_xauusd_4h_e41991e1.mq5                                      |
//| Ruptura de maximos de n_entrada barras en el oro, con filtro de  |
//| tendencia primaria; salida por canal opuesto de n_salida barras  |
//| o por perdida de la media de tendencia.                          |
//|                                                                  |
//| LOS DOS CANALES USAN shift(1) SOBRE HIGH/LOW, NO SOBRE CLOSE      |
//|   `canal_superior = high.shift(1).rolling(n_entrada).max()` y    |
//|   `canal_inferior = low.shift(1).rolling(n_salida).min()`: se    |
//|   leen desde la barra 2, y son de maximos/minimos, no de cierres.|
//|                                                                  |
//| LA MEDIA DE TENDENCIA NO VA DESPLAZADA                            |
//|   `media_tendencia = close.rolling(ma_tendencia).mean()` incluye |
//|   la barra que decide, y filtra tanto la entrada como la salida. |
//|                                                                  |
//| SIN MAQUINA DE ESTADOS: entradas y salidas son condiciones       |
//|   crudas e independientes, 0 conflictos. La guarda queda igual.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNEntrada    = 39;    // n_entrada
input int      InpNSalida     = 13;    // n_salida
input int      InpMaTendencia = 195;   // ma_tendencia
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Maximo de `n` altos terminando en `desp`.
bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- Minimo de `n` bajos terminando en `desp`.
bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal_superior = 0.0, canal_inferior = 0.0, media = 0.0;
   bool hay_sup  = MaxAltos(2, InpNEntrada, canal_superior);
   bool hay_inf  = MinBajos(2, InpNSalida, canal_inferior);
   bool hay_media = Media(1, InpMaTendencia, media);

   bool entrada = hay_sup && hay_media && (c1 > canal_superior) && (c1 > media);
   bool salida  = (hay_inf && (c1 < canal_inferior)) || (hay_media && (c1 < media));

   //--- Conflicto: 0 barras en el fuente. La guarda queda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
