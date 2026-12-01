//+------------------------------------------------------------------+
//| TREN_xauusd_4h_5bdfe5ef.mq5                                      |
//| Port de "Seguimiento de tendencia por ruptura de Donchian con    |
//| filtro de pendiente larga en el oro".                             |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL RETARDO DE LA PENDIENTE SALE DE n_tend, NO ES UN PARAMETRO    |
//|   `lag = max(1, n_tend // 2)`. Con n_tend = 91 son 45 barras.    |
//|   No aparece en PARAM_SPACE: es una constante derivada, y quien  |
//|   la porte como parametro libre estara portando otra estrategia. |
//|   Va fija en el EA, calculada del mismo n_tend.                   |
//|                                                                  |
//| `sma_tend_ref` ES LA MISMA MEDIA, 45 BARRAS ATRAS                |
//|   No es una segunda media mas larga. Se obtiene pidiendo la      |
//|   media de n_tend con desplazamiento `1 + lag`.                   |
//|                                                                  |
//| LOS CANALES DESPLAZAN; LA MEDIA NO                                |
//|   `high.shift(1).rolling(n)` EXCLUYE la barra que decide y       |
//|   empieza en la 2. `close.rolling(n_tend).mean()` la INCLUYE y   |
//|   empieza en la 1.                                                |
//|                                                                  |
//| LA SALIDA ES UN OR Y CADA RAMA VIVE SOLA                          |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCanal  = 10;   // canal de ruptura, sobre maximos (n_canal)
input int      InpNTend   = 91;   // media de tendencia (n_tend)
input int      InpNSalida = 7;    // canal de salida, sobre minimos (n_salida)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

// `lag = max(1, n_tend // 2)` del fuente. Derivado, no parametro.
int lag = 1;

int OnInit()
  {
   lag = MathMax(1, (int)(InpNTend / 2));
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltos(const int desplaz, const int periodo, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desplaz, periodo, h) != periodo) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desplaz, const int periodo, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desplaz, periodo, l) != periodo) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double canal_alto, canal_bajo, sma_tend, sma_ref;
   // Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxAltos(2, InpNCanal, canal_alto);
   bool hay_bajo = MinBajos(2, InpNSalida, canal_bajo);
   // La media la INCLUYE: empieza en la 1.
   bool hay_sma  = MediaCierres(1, InpNTend, sma_tend);
   // La MISMA media, `lag` barras atras.
   bool hay_ref  = MediaCierres(1 + lag, InpNTend, sma_ref);

   // `pendiente = sma_tend - sma_tend_ref`, y `pendiente > 0`.
   bool pendiente_positiva = hay_sma && hay_ref && (sma_tend - sma_ref) > 0.0;

   bool entrada = hay_alto && cierre > canal_alto && pendiente_positiva;

   bool salida = (hay_bajo && cierre < canal_bajo)
                 || (hay_sma && cierre < sma_tend);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
