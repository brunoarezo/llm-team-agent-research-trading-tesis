//+------------------------------------------------------------------+
//| TREN_usdjpy_4h_1961a91f.mq5                                      |
//| Ruptura de canal Donchian en usdjpy con filtro de media, salida  |
//| por canal corto opuesto o por trailing de ATR sobre el maximo    |
//| desde la entrada.                                                 |
//|                                                                  |
//| LOS DOS CANALES VAN DESPLAZADOS; LA MEDIA Y EL ATR NO             |
//|   `close.shift(1).rolling(n).max()`/`.min()` excluyen la barra   |
//|   que decide; `ma_filtro` y `atr14` la incluyen.                 |
//|                                                                  |
//| LA DISTANCIA DEL STOP SE CONGELA EN LA ENTRADA                    |
//|   `entry_atr_stop_dist = atr14[i] * atr_mult` en la barra de      |
//|   entrada; el trailing compara contra ESE valor, no el ATR        |
//|   corriente.                                                      |
//|                                                                  |
//| ENTRADA Y SALIDA SON LA PROPIA TRANSICION DE ESTADO               |
//|   El fuente construye `entries`/`exits` dentro del bucle de       |
//|   `in_position`: 132 entradas, 132 salidas, 0 conflictos.         |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE,       |
//| ACOTADO A InpDesde.                                               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNEntrada = 75;                   // n_entrada
input int      InpNSalida  = 18;                   // n_salida
input int      InpMaFiltro = 82;                   // ma_filtro
input double   InpAtrMult  = 2.4616419176489583;   // atr_mult
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_PERIODO 14

CTesisArnes arnes;

bool     g_dentro      = false;
double   g_max_desde   = 0.0;
double   g_dist_stop   = 0.0;
bool     g_dist_valida = false;
datetime g_ultima      = 0;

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

bool AtrSimple(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

//--- Un paso de la maquina de estados sobre la barra `desp`.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return;

   double dh = 0.0, ma = 0.0, atr = 0.0;
   bool hay_dh  = MaxCierres(desp + 1, InpNEntrada, dh);
   bool hay_ma  = Media(desp, InpMaFiltro, ma);
   bool hay_atr = AtrSimple(desp, ATR_PERIODO, atr);
   bool valido  = hay_dh && hay_ma && hay_atr;

   if(!g_dentro)
     {
      bool entry_signal = valido && (c > dh) && (c > ma);
      if(entry_signal)
        {
         entrada       = true;
         g_dentro      = true;
         g_max_desde   = c;
         g_dist_stop   = atr * InpAtrMult;
         g_dist_valida = true;
        }
      return;
     }

   if(c > g_max_desde) g_max_desde = c;

   double dl = 0.0;
   bool donchian_exit = valido && MinCierres(desp + 1, InpNSalida, dl) && (c < dl);
   bool atr_stop_hit  = g_dist_valida && ((g_max_desde - c) > g_dist_stop);

   if(donchian_exit || atr_stop_hit)
     {
      salida        = true;
      g_dentro      = false;
      g_dist_valida = false;
     }
  }

void Reconstruir(void)
  {
   g_dentro      = false;
   g_dist_valida = false;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      bool e = false, s = false;
      EvaluarBarra(d, e, s);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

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
