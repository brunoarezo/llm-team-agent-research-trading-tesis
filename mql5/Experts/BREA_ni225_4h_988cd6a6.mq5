//+------------------------------------------------------------------+
//| BREA_ni225_4h_988cd6a6.mq5                                       |
//| Port de "Ruptura de canal de Donchian de medio plazo en el       |
//| Nikkei con filtro de tendencia superior y salida por canal       |
//| opuesto".                                                         |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| `valid` APAGA LAS DOS MASCARAS                                    |
//|   `exits = (...) & valid` con las tres series. Durante el        |
//|   calentamiento no hay ni entrada ni salida, al reves que en los |
//|   ports donde cada rama de la salida vive sola.                   |
//|                                                                  |
//| LOS CANALES SON DE CIERRES Y LLEVAN shift(1); LA MEDIA NO        |
//|   `close.shift(1).rolling(n)` EXCLUYE la barra que decide y      |
//|   empieza en la 2. `close.rolling(65).mean()` la INCLUYE.         |
//|                                                                  |
//| MASCARAS PURAS, SIN MAQUINA DE ESTADOS                            |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpEntryN  = 17;   // canal de ruptura (entry_n)
input int      InpExitN   = 5;    // canal de salida (exit_n)
input int      InpMaTrend = 65;   // media de tendencia (ma_trend)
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double canal_alto, canal_bajo, media;
   bool hay_alto  = MaxCierres(2, InpEntryN, canal_alto);
   bool hay_bajo  = MinCierres(2, InpExitN, canal_bajo);
   bool hay_media = MediaCierres(1, InpMaTrend, media);

   // `valid`: las tres, para las dos mascaras.
   if(!hay_alto || !hay_bajo || !hay_media)
      return;

   bool entrada = cierre > canal_alto && cierre > media;
   bool salida  = cierre < canal_bajo || cierre < media;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
