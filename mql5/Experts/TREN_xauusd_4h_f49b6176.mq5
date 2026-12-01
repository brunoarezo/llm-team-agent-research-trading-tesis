//+------------------------------------------------------------------+
//| TREN_xauusd_4h_f49b6176.mq5                                      |
//| Tendencia en el oro con doble ventana: sobre la media lenta      |
//| creciente y rompiendo el maximo de cierres de la ventana rapida; |
//| salida por minimo de minimos corto o bajo la media lenta.        |
//|                                                                  |
//| SIN ESTADO: SENALES VECTORIZADAS                                 |
//|   entries = close > lenta & close > max_rapida_prev              |
//|             & lenta > lenta.shift(ventana_rapida)                |
//|   exits   = close < min_salida_prev | close < lenta              |
//|                                                                  |
//| LOS CANALES VAN DESPLAZADOS, LA MEDIA NO                         |
//|   max de CIERRES y min de MINIMOS con `.shift(1)`: se leen desde |
//|   la barra 2. La media lenta incluye la barra 1; la de           |
//|   comparacion es la misma media ventana_rapida barras atras (la  |
//|   pendiente usa ventana_rapida, no un parametro propio).         |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 0. La guarda queda  |
//| por regla.                                                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVentanaLenta  = 45;   // ventana_lenta
input int      InpVentanaRapida = 15;   // ventana_rapida
input int      InpSalidaBarras  = 5;    // salida_barras
input string   InpSalida        = "trades_mt5.csv";
input datetime InpDesde         = D'2018.01.01';
input datetime InpHasta         = D'2026.05.09';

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

//--- Maximo de `n` cierres terminando en `desp`.
bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//--- Minimo de `n` minimos terminando en `desp`.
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

   double lenta = 0.0, lenta_prev = 0.0, max_prev = 0.0, min_prev = 0.0;
   bool hay_lenta = Media(1, InpVentanaLenta, lenta);
   bool hay_prev  = Media(1 + InpVentanaRapida, InpVentanaLenta, lenta_prev);
   bool hay_max   = MaxCierres(2, InpVentanaRapida, max_prev);
   bool hay_min   = MinBajos(2, InpSalidaBarras, min_prev);

   bool creciente = hay_lenta && hay_prev && (lenta > lenta_prev);

   bool entrada = hay_lenta && (c1 > lenta)
                  && hay_max && (c1 > max_prev)
                  && creciente;
   bool salida  = (hay_min && (c1 < min_prev)) || (hay_lenta && (c1 < lenta));

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
