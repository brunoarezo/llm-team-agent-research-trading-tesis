//+------------------------------------------------------------------+
//| TREN_xauusd_4h_3f82465b.mq5                                      |
//| Port de "Continuacion de tendencia de horizonte medio en el oro  |
//| con confirmacion de cierre en el extremo del rango".              |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| ES LA MISMA ESTRATEGIA QUE TREN_xauusd_4h_a0b41660               |
//|   Canal de cierres desplazado para entrar, canal de cierres      |
//|   desplazado para salir, y una media sin desplazar como filtro.  |
//|   Cambian los nombres de los parametros y sus valores. Ese port  |
//|   ya paso la puerta, asi que este hereda su estructura entera.   |
//|                                                                  |
//| LOS DOS CANALES LLEVAN shift(1); LA MEDIA NO                     |
//|   `close.shift(1).rolling(n).max()` y `.min()` EXCLUYEN la barra |
//|   que decide, asi que empiezan en la barra 2. `close.rolling(    |
//|   n_ma).mean()` NO lleva shift y la INCLUYE: empieza en la 1.    |
//|   Desplazar las tres por igual mete un desfase en la mitad de    |
//|   las condiciones y el emparejamiento se cae entero.             |
//|                                                                  |
//| LOS CANALES SON DE CIERRES, NO DE MAXIMOS NI MINIMOS             |
//|   El fuente usa `close.rolling(...)`, no `high` ni `low`. Con    |
//|   maximos el canal queda mas alto y la ruptura casi no dispara.  |
//|                                                                  |
//| MASCARAS PURAS, SIN MAQUINA DE ESTADOS                           |
//|   `entries` y `exits` son expresiones booleanas barra a barra;   |
//|   no hay estado que arrastrar. La barra que trae las dos se      |
//|   descarta entera, que es lo que hace el motor.                  |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNBreak = 56;   // canal de ruptura (n_break)
input int      InpNMa    = 65;   // media del filtro de tendencia (n_ma)
input int      InpNExit  = 9;    // canal de salida (n_exit)
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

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

   double canal_alto, canal_bajo, media;
   // Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto  = MaxCierres(2, InpNBreak, canal_alto);
   bool hay_bajo  = MinCierres(2, InpNExit,  canal_bajo);
   // La media la INCLUYE: empieza en la 1.
   bool hay_media = MediaCierres(1, InpNMa, media);

   // `entries = (close > highest_break) & (close > ma)` — las dos condiciones
   // exigen dato, y un NaN en cualquiera hace la entrada falsa.
   bool entrada = hay_alto && hay_media && cierre > canal_alto && cierre > media;

   // `exits = (close < lowest_exit) | (close < ma)` — es un OR, asi que cada
   // rama dispara por su cuenta y un NaN solo anula su propia rama.
   bool salida = (hay_bajo && cierre < canal_bajo) || (hay_media && cierre < media);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
