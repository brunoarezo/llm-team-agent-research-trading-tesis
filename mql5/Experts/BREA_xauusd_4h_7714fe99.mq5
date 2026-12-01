//+------------------------------------------------------------------+
//| BREA_xauusd_4h_7714fe99.mq5                                      |
//| Port de "Ruptura de canal de Donchian largo en el oro con salida |
//| por trailing de minimos".                                         |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| SOLO LAS SALIDAS SALEN DE LA MAQUINA DE ESTADOS                   |
//|   `entries` se devuelve CRUDA: toda barra que cumple ruptura y   |
//|   filtro la enciende, este o no en posicion. La maquina solo     |
//|   construye `exits`. El motor recibe una mascara de entrada muy  |
//|   poblada y entra en la primera que le pilla plano.               |
//|                                                                  |
//|   El port hace lo mismo: `entrada` es la condicion cruda y el    |
//|   arnes decide; `siguiendo` existe solo para saber desde que     |
//|   precio medir el stop.                                           |
//|                                                                  |
//| EL STOP SE MIDE DESDE EL CIERRE DE LA BARRA DE SEÑAL              |
//|   `precio_entrada = close_vals[i]`, no el precio de llenado. El  |
//|   motor ejecuta en la apertura de la barra siguiente y paga otro |
//|   precio, pero el stop del fuente no lo usa. Tomar el precio     |
//|   real de la orden movería el stop en cada operacion.             |
//|                                                                  |
//| LA VENTANA DEL ATR ES 20 FIJO                                     |
//|   `tr.rolling(20).mean()`. No esta en PARAM_SPACE y no depende   |
//|   de stop_atr, que es solo el multiplicador. Es el tercer port   |
//|   de la tanda con una constante que parece parametro.             |
//|                                                                  |
//| DOS STOPS QUE SE EVALUAN LOS DOS                                  |
//|   El fuente comprueba trailing y ATR por separado y con dos `if` |
//|   independientes: cualquiera de los dos cierra, y un NaN en uno  |
//|   no anula el otro.                                               |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCanal  = 42;                  // canal de ruptura, sobre maximos (n_canal)
input int      InpNFiltro = 44;                  // media del filtro (n_filtro)
input int      InpNSalida = 9;                   // canal de trailing, sobre minimos (n_salida)
input double   InpStopAtr = 5.809224855892809;   // multiplicador del stop (stop_atr)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

// Fijo del fuente, no parametro.
#define ATR_N 20

CTesisArnes arnes;

// La maquina de estados del fuente: existe para recordar el precio de
// referencia del stop, no para decidir si operar.
bool   siguiendo      = false;
double precio_entrada = 0.0;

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
//| Media simple del True Range. No es iATR (Wilder).                |
//+------------------------------------------------------------------+
bool MediaTr(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);

   double suma = 0.0;
   for(int k = 1; k < n; k++)
     {
      double previo = c[k - 1];
      suma += MathMax(h[k] - l[k],
                      MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }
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

   double canal_max, filtro_sma, salida_min, atr;
   // Los canales EXCLUYEN la barra que decide; la media la INCLUYE.
   bool hay_canal  = MaxAltos(2, InpNCanal, canal_max);
   bool hay_filtro = MediaCierres(1, InpNFiltro, filtro_sma);
   bool hay_min    = MinBajos(2, InpNSalida, salida_min);
   bool hay_atr    = MediaTr(1, ATR_N, atr);

   // `entries` cruda: ruptura y filtro, sin mirar si hay posicion.
   bool entrada = hay_canal && hay_filtro && cierre > canal_max && cierre > filtro_sma;

   bool salida = false;

   if(!siguiendo)
     {
      if(entrada)
        {
         siguiendo = true;
         precio_entrada = cierre;   // el cierre de la barra de señal
        }
     }
   else
     {
      // Los dos stops se evaluan por separado: uno con NaN no anula al otro.
      if(hay_min && cierre < salida_min)
         salida = true;
      if(hay_atr && cierre < precio_entrada - InpStopAtr * atr)
         salida = true;

      if(salida)
        {
         siguiendo = false;
         precio_entrada = 0.0;
        }
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
