//+------------------------------------------------------------------+
//| TREN_ndx_1h_611f15c8.mq5                                         |
//| Port de "Seguimiento de tendencia por ruptura de Donchian con    |
//| filtro de pendiente larga en el Nasdaq".                          |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA PENDIENTE ES LA MISMA MEDIA VISTA DOS VECES                   |
//|   `sma_tend_ref = sma_tend.shift(n_pend)` NO es otra media mas   |
//|   larga: es LA MISMA media de n_tend barras, calculada n_pend    |
//|   barras atras. Se obtiene pidiendo la media con desplazamiento  |
//|   `1 + n_pend` en vez de 1.                                       |
//|                                                                  |
//|   Portarlo como una segunda media de distinto periodo es el      |
//|   error natural aqui, y da una serie parecida que no coincide.   |
//|                                                                  |
//| CANALES SOBRE MAXIMOS Y MINIMOS, DESPLAZADOS; LA MEDIA NO        |
//|   `high.rolling(n_canal).max().shift(1)` EXCLUYE la barra que    |
//|   decide y empieza en la 2. `close.rolling(n_tend).mean()` no    |
//|   lleva shift y la INCLUYE: empieza en la 1.                      |
//|                                                                  |
//| LA SALIDA ES UN OR Y CADA RAMA VIVE SOLA                          |
//|   Sin canal de salida todavia, la salida se reduce a perder la   |
//|   media. No se anula entera.                                      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCanal  = 55;    // canal de ruptura, sobre maximos (n_canal)
input int      InpNTend   = 149;   // media de tendencia (n_tend)
input int      InpNPend   = 12;    // barras atras para medir la pendiente (n_pend)
input int      InpNSalida = 55;    // canal de salida, sobre minimos (n_salida)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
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
   // La MISMA media, n_pend barras atras.
   bool hay_ref  = MediaCierres(1 + InpNPend, InpNTend, sma_ref);

   bool pendiente_positiva = hay_sma && hay_ref && sma_tend > sma_ref;

   // `entries = (close > donchian_high) & (sma_tend > sma_tend_ref)` — un AND.
   bool entrada = hay_alto && cierre > canal_alto && pendiente_positiva;

   // `exits = (close < donchian_low) | (close < sma_tend)` — un OR.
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
