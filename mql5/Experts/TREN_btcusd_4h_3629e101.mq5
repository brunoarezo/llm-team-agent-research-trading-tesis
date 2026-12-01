//+------------------------------------------------------------------+
//| TREN_btcusd_4h_3629e101.mq5                                      |
//| Ruptura de canal de maximos en bitcoin con filtro de pendiente   |
//| de media y salida por canal, stop ATR congelado en la entrada o  |
//| cruce de media.                                                   |
//|                                                                  |
//| LOS DOS CANALES VAN DESPLAZADOS; LA MEDIA Y SU PENDIENTE NO      |
//|   `high.shift(1).rolling(n_canal).max()` y                       |
//|   `low.shift(1).rolling(n_canal//2).min()`: excluyen la barra    |
//|   que decide. `sma_m` SI la incluye; `sma_m.shift(m_media//2)`   |
//|   es la propia media, no el precio, desplazada.                  |
//|                                                                  |
//| EL STOP ATR SE CONGELA EN LA ENTRADA                              |
//|   `entry_atr` es el ATR(14) de la barra de entrada; el stop usa  |
//|   SIEMPRE ese valor, no el ATR corriente de cada barra.          |
//|                                                                  |
//| ENTRIES ES CRUDA; LA SALIDA SALE DE LA MAQUINA DE ESTADOS        |
//|   `entries` se devuelve sin filtrar por posicion. El bucle solo  |
//|   abre si no estaba dentro, y el estado (precio y atr de         |
//|   entrada) se repone solo con Calentar(), porque no es una       |
//|   cantidad que se "olvide": hay que reconstruirla exacta desde   |
//|   la barra mas vieja posterior a InpDesde. Sin conflictos en el  |
//|   `.md` (0), la guarda queda igual por regla.                    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNCanal  = 48;                   // n_canal
input int      InpMMedia  = 31;                   // m_media
input double   InpKAtr    = 4.024247142717127;    // k_atr
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_PERIODO 14

CTesisArnes arnes;

bool     g_dentro        = false;
double   g_precio_entr   = 0.0;
double   g_atr_entr      = 0.0;
bool     g_atr_entr_ok   = false;
datetime g_ultima        = 0;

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

//--- Senal de entrada cruda de la barra `desp`.
bool Entrada(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   double canal_max = 0.0;
   if(!MaxAltos(desp + 1, InpNCanal, canal_max)) return(false);
   if(c <= canal_max) return(false);

   double sma = 0.0;
   if(!Media(desp, InpMMedia, sma)) return(false);
   if(c <= sma) return(false);

   int half_m = MathMax(1, InpMMedia / 2);
   double sma_prev = 0.0;
   if(!Media(desp + half_m, InpMMedia, sma_prev)) return(false);

   return(sma > sma_prev);
  }

//--- Un paso de la maquina de salida sobre la barra `desp`. Devuelve
//--- verdadero si esa barra cierra la posicion.
bool Paso(const int desp)
  {
   if(!g_dentro)
     {
      if(Entrada(desp))
        {
         g_dentro      = true;
         g_precio_entr = iClose(_Symbol, _Period, desp);
         g_atr_entr_ok = AtrSimple(desp, ATR_PERIODO, g_atr_entr);
        }
      return(false);
     }

   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   int half_n = MathMax(1, InpNCanal / 2);
   double canal_min = 0.0;
   bool cond_canal = MinBajos(desp + 1, half_n, canal_min) && (c < canal_min);

   bool cond_atr = g_atr_entr_ok && (c < g_precio_entr - InpKAtr * g_atr_entr);

   double sma = 0.0;
   bool cond_sma = Media(desp, InpMMedia, sma) && (c < sma);

   if(cond_canal || cond_atr || cond_sma)
     {
      g_dentro      = false;
      g_atr_entr_ok = false;
      return(true);
     }
   return(false);
  }

//--- Repite la maquina desde la barra mas vieja posterior a InpDesde.
void Reconstruir(void)
  {
   g_dentro      = false;
   g_atr_entr_ok = false;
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
