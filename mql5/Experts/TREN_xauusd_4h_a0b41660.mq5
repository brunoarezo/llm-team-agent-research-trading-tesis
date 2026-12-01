//+------------------------------------------------------------------+
//| TREN_xauusd_4h_a0b41660.mq5                                      |
//| Port de "Continuacion de tendencia del oro por cierre en el      |
//| extremo del canal de 60 barras con salida por canal medio".       |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| DOS CANALES DESPLAZADOS Y UNA MEDIA QUE NO LO ESTA                |
//|   `canal_max` y `canal_min_salida` llevan `.shift(1)`, asi que    |
//|   excluyen la barra que decide; `media_filtro` NO lo lleva y la   |
//|   incluye. Desplazar las tres por igual mete un desfase en la     |
//|   mitad de las condiciones.                                       |
//|                                                                  |
//| LOS CANALES SON DE CIERRES, NO DE MAXIMOS NI MINIMOS              |
//|   `close.rolling(n).max()`, no `high.rolling(n).max()`. Con       |
//|   maximos el canal queda mas alto y la ruptura casi no dispara.   |
//|                                                                  |
//| MASCARAS PURAS, SIN MAQUINA DE ESTADOS                            |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCanal  = 79;   // canal de ruptura
input int      InpNFiltro = 88;   // media del filtro de tendencia
input int      InpNSalida = 9;    // canal de salida
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMinimum(c)];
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

   double canal_max, canal_min, media;
   // Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_max   = MaxCierres(2, InpNCanal, canal_max);
   bool hay_min   = MinCierres(2, InpNSalida, canal_min);
   // La media la INCLUYE: empieza en la 1.
   bool hay_media = MediaCierres(1, InpNFiltro, media);

   bool entrada = hay_max && hay_media && cierre > canal_max && cierre > media;
   bool salida  = (hay_min && cierre < canal_min) || (hay_media && cierre < media);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
