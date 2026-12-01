//+------------------------------------------------------------------+
//| TREN_btcusd_4h_3714e85b.mq5                                      |
//| Continuacion de tendencia en bitcoin: ruptura de canal de        |
//| cierres con media larga de pendiente positiva, salida por canal  |
//| opuesto, perdida de la media o plazo.                             |
//|                                                                   |
//| LOS DOS CANALES VAN DESPLAZADOS; LA MEDIA LARGA NO                |
//|   `close.shift(1).rolling(canal).max()` y `.min()` excluyen la   |
//|   barra que decide; `ma_largo` la incluye.                        |
//|                                                                   |
//| LA PENDIENTE COMPARA LA MEDIA CON ELLA MISMA `lag` BARRAS ATRAS   |
//|   lag = max(ma_largo // 4, 1).                                    |
//|                                                                   |
//| ENTRIES ES CRUDA; LA SALIDA SALE DE LA MAQUINA DE ESTADOS         |
//|   `entries` se devuelve sin filtrar, pero el bucle solo abre si   |
//|   no estaba dentro (en_posicion/barras_en_posicion); por eso hace |
//|   falta Calentar() exacto desde la barra mas vieja posterior a   |
//|   InpDesde. Sin conflictos en el `.md` (0).                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCanal       = 26;    // canal
input int      InpMaLargo     = 66;    // ma_largo
input int      InpCanalSalida = 14;    // canal_salida
input int      InpHoldMax     = 103;   // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool     g_dentro = false;
int      g_barras = 0;
datetime g_ultima = 0;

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

//--- Senal de entrada cruda de la barra `desp`.
bool Entrada(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   double canal_max_prev = 0.0;
   if(!MaxCierres(desp + 1, InpCanal, canal_max_prev)) return(false);
   if(c <= canal_max_prev) return(false);

   double ma_largo = 0.0;
   if(!Media(desp, InpMaLargo, ma_largo)) return(false);
   if(c <= ma_largo) return(false);

   int lag = MathMax(InpMaLargo / 4, 1);
   double ma_lag = 0.0;
   if(!Media(desp + lag, InpMaLargo, ma_lag)) return(false);

   return((ma_largo - ma_lag) > 0.0);
  }

//--- Un paso de la maquina de estados sobre la barra `desp`. Devuelve
//--- verdadero si esa barra emite salida.
bool Paso(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);

   if(g_dentro)
     {
      g_barras++;

      bool salida_canal = false, salida_media = false;
      double canal_min_prev = 0.0;
      if(c > 0.0 && MinCierres(desp + 1, InpCanalSalida, canal_min_prev))
         salida_canal = (c < canal_min_prev);
      double ma_largo = 0.0;
      if(c > 0.0 && Media(desp, InpMaLargo, ma_largo))
         salida_media = (c < ma_largo);

      if(salida_canal || salida_media || g_barras >= InpHoldMax)
        {
         g_dentro = false;
         g_barras = 0;
         return(true);
        }
      return(false);
     }

   if(Entrada(desp))
     {
      g_dentro = true;
      g_barras = 0;
     }
   return(false);
  }

void Reconstruir(void)
  {
   g_dentro = false;
   g_barras = 0;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
      Paso(d);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   //--- `entries` es cruda: se emite aunque haya posicion abierta.
   bool entrada = Entrada(1);
   bool salida  = Paso(1);

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
