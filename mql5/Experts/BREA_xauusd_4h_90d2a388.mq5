//+------------------------------------------------------------------+
//| BREA_xauusd_4h_90d2a388.mq5                                      |
//| Port de "Ruptura Donchian de largo horizonte en el oro con       |
//| salida por banda opuesta corta".                                  |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| ESTE ATR SI ES WILDER, Y AUN ASI NO SE PUEDE USAR iATR           |
//|   `tr.ewm(alpha=1/atr_n, adjust=False)` es exactamente el        |
//|   suavizado de Wilder. Es el unico port de la tanda donde el     |
//|   indicador nativo seria conceptualmente el correcto.             |
//|                                                                  |
//|   Y sigue sin servir: `iATR` SIEMBRA con la media simple de los  |
//|   primeros atr_n True Ranges, y pandas siembra con el primero    |
//|   (y_0 = x_0). Las dos series convergen pero no coinciden, y en  |
//|   un stop la diferencia se traduce en salidas distintas.          |
//|                                                                  |
//|   Con alpha = 1/27 el peso de una barra n atras es (26/27)^n:    |
//|   hacen falta unas 1.000 barras para que el sembrado deje de     |
//|   notarse en double. Por eso el ATR se mantiene INCREMENTAL,     |
//|   igual que la EMA de TREN_ni225_4h_818d1548.                     |
//|                                                                  |
//| EL STOP ES UN TRAILING SOBRE EL MAXIMO DE CIERRES                 |
//|   `running_max` es el mayor CIERRE desde la entrada —no el mayor |
//|   maximo— y arranca en el cierre de la propia barra de entrada.  |
//|   La distancia se mide con el ATR de la barra ACTUAL, no con el  |
//|   de la entrada: el stop se mueve tambien cuando cambia la       |
//|   volatilidad, no solo cuando sube el precio.                     |
//|                                                                  |
//| `entries` SE DEVUELVE CRUDA                                       |
//|   Solo las salidas salen de la maquina de estados.                |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNEntrada = 55;                  // canal de ruptura (n_entrada)
input int      InpNSalida  = 5;                   // canal de salida (n_salida)
input int      InpAtrN     = 27;                  // ventana del ATR (atr_n)
input double   InpStopAtr  = 2.136246434539629;   // stop en ATR (stop_atr)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

// Medido en TREN_ni225: con ~1.000 barras el sembrado deja de notarse.
#define COLA_ATR 1000

CTesisArnes arnes;

double atr           = 0.0;
bool   atr_sembrado  = false;
bool   siguiendo     = false;
double maximo_cierre = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

double TrEn(const double h, const double l, const double previo)
  {
   return(MathMax(h - l, MathMax(MathAbs(h - previo), MathAbs(l - previo))));
  }

//+------------------------------------------------------------------+
//| Siembra el ATR recorriendo la historia disponible, como pandas:  |
//| y_0 = primer True Range, y despues la recursion de Wilder.       |
//+------------------------------------------------------------------+
bool SembrarAtr()
  {
   double h[], l[], c[];
   int got = CopyHigh(_Symbol, _Period, 1, COLA_ATR, h);
   if(got <= InpAtrN) return(false);
   if(CopyLow(_Symbol,   _Period, 1, got, l) != got) return(false);
   if(CopyClose(_Symbol, _Period, 1, got, c) != got) return(false);

   double alpha = 1.0 / InpAtrN;
   double y = TrEn(h[1], l[1], c[0]);      // primer TR disponible
   for(int k = 2; k < got; k++)
      y = alpha * TrEn(h[k], l[k], c[k - 1]) + (1.0 - alpha) * y;

   atr = y;
   atr_sembrado = true;
   return(true);
  }

void ActualizarAtr()
  {
   double h = iHigh(_Symbol, _Period, 1);
   double l = iLow(_Symbol, _Period, 1);
   double p = iClose(_Symbol, _Period, 2);
   if(h == 0.0 || l == 0.0 || p == 0.0) return;

   double alpha = 1.0 / InpAtrN;
   atr = alpha * TrEn(h, l, p) + (1.0 - alpha) * atr;
  }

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

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   if(!atr_sembrado)
     {
      if(!SembrarAtr()) return;
     }
   else
      ActualizarAtr();

   double canal_alto, canal_bajo;
   // Los dos canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxAltos(2, InpNEntrada, canal_alto);
   bool hay_bajo = MinBajos(2, InpNSalida, canal_bajo);

   // `entries` cruda.
   bool entrada = hay_alto && cierre > canal_alto;

   bool salida = false;

   if(siguiendo)
     {
      if(cierre > maximo_cierre)
         maximo_cierre = cierre;

      bool sale_canal = hay_bajo && cierre < canal_bajo;
      // La distancia usa el ATR de la barra ACTUAL, no el de la entrada.
      bool sale_stop  = cierre < (maximo_cierre - atr * InpStopAtr);

      if(sale_canal || sale_stop)
        {
         salida = true;
         siguiendo = false;
         maximo_cierre = 0.0;
        }
     }
   else
     {
      if(entrada)
        {
         siguiendo = true;
         maximo_cierre = cierre;   // arranca en el cierre de la barra de entrada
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
