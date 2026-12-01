//+------------------------------------------------------------------+
//| TREN_xauusd_4h_7616ef4c.mq5                                      |
//| Port de "Seguimiento de tendencia por ruptura de canal de        |
//| Donchian en el oro con filtro de pendiente de largo plazo".       |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL CANAL ES DE MAXIMOS Y MINIMOS, NO DE CIERRES                  |
//|   `high.rolling(n_don).max()` y `low.rolling(n_sal).min()`. Es   |
//|   la diferencia con los otros ports de esta familia, que usan    |
//|   `close.rolling(...)`. Con cierres el canal alto queda mas bajo |
//|   y la ruptura dispara de mas.                                    |
//|                                                                  |
//| LOS CANALES LLEVAN shift(1); LAS DOS MEDIAS NO                   |
//|   `.rolling(n).max().shift(1)` EXCLUYE la barra que decide, asi  |
//|   que empieza en la 2. `ma_fast` y `ma_slow` NO llevan shift y   |
//|   la INCLUYEN: empiezan en la 1.                                  |
//|                                                                  |
//| LA RUPTURA ES >=, NO >                                            |
//|   `close >= ind["canal_alto"]`. Con `>` estricto se pierden las  |
//|   barras que cierran justo en el maximo del canal, que en un     |
//|   canal de maximos no son raras.                                  |
//|                                                                  |
//| LA SALIDA ES UN OR Y CADA RAMA VIVE SOLA                          |
//|   Sin canal todavia, `ruptura_bajista` es falsa y la salida se   |
//|   reduce al cruce de medias. No se anula la salida entera.       |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNDon   = 33;    // canal de ruptura, sobre maximos (n_don)
input int      InpNSal   = 9;     // canal de salida, sobre minimos (n_sal)
input int      InpNFast  = 13;    // media rapida (n_fast)
input int      InpNSlow  = 126;   // media lenta (n_slow)
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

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

   double canal_alto, canal_bajo, ma_fast, ma_slow;
   // Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxAltos(2, InpNDon, canal_alto);
   bool hay_bajo = MinBajos(2, InpNSal, canal_bajo);
   // Las medias la INCLUYEN: empiezan en la 1.
   bool hay_fast = MediaCierres(1, InpNFast, ma_fast);
   bool hay_slow = MediaCierres(1, InpNSlow, ma_slow);

   bool hay_tendencia   = hay_fast && hay_slow;
   bool tendencia_alza  = hay_tendencia && ma_fast > ma_slow;
   bool cruce_bajista   = hay_tendencia && ma_fast < ma_slow;

   // `entries = (close >= canal_alto) & (ma_fast > ma_slow)` — un AND, asi que
   // le falta cualquiera de las dos y no hay entrada.
   bool entrada = hay_alto && cierre >= canal_alto && tendencia_alza;

   // `exits = (close < canal_bajo) | (ma_fast < ma_slow)` — un OR.
   bool salida = (hay_bajo && cierre < canal_bajo) || cruce_bajista;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
