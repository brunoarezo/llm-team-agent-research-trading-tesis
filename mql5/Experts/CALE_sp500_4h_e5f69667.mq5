//+------------------------------------------------------------------+
//| CALE_sp500_4h_e5f69667.mq5                                       |
//| Calendario en el S&P 4h: compra en los dias <= dia_entrada (0 =  |
//| solo lunes) cuando el cierre ANTERIOR queda en la parte baja del |
//| rango de rango_bars barras; suelta al cerrar por encima de la    |
//| media de cierres o a hold_bars barras.                           |
//|                                                                  |
//| TODO EL RANGO ESTA DESPLAZADO UNA BARRA                          |
//|   rolling_high / rolling_low / rolling_mean son rolling(n) con   |
//|   .shift(1): ventana de desp+1 a desp+n. La posicion usa el      |
//|   cierre previo (close.shift(1)), no el de la barra que decide.  |
//|   Rango cero da NaN y la entrada es falsa.                       |
//|                                                                  |
//| LA SALIDA POR REVERSION COMPARA EL CIERRE DE LA BARRA ACTUAL     |
//|   contra la media desplazada (de las n barras anteriores).       |
//|                                                                  |
//| EL PLAZO ES i >= entrada + hold_bars, es decir barras >= hold.   |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES                      |
//|   El fuente entra solo estando fuera y sale solo estando dentro  |
//|   (if / else), asi que su estado es el del motor. La guarda      |
//|   queda por regla.                                               |
//|                                                                  |
//| EL ESTADO SE CALIENTA: en_posicion bloquea entradas; Calentar()  |
//| repasa la historia previa al arranque desplazado, sin operar.    |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDiaEntrada     = 0;                     // dia_entrada (0 = lunes)
input int      InpRangoBars      = 13;                    // rango_bars
input double   InpUmbralPosicion = 0.17646803126079125;   // umbral_posicion
input int      InpHoldBars       = 11;                    // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- rolling_mean desplazada: media de los cierres desp+1 .. desp+n.
bool MediaPrevia(const int desp, double &salida)
  {
   int n = InpRangoBars;
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp + 1, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- cond_entrada del fuente en la barra `desp`.
bool CondicionEntrada(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   int dow = (st.day_of_week + 6) % 7;            // pandas: 0 = lunes
   if(dow > InpDiaEntrada) return(false);

   int n = InpRangoBars;
   if(n < 1) return(false);
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp + 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,  _Period, desp + 1, n, l) != n) return(false);
   double alto = h[ArrayMaximum(h)];
   double bajo = l[ArrayMinimum(l)];
   double rango = alto - bajo;
   if(rango == 0.0) return(false);                // replace(0, nan)
   double previo = iClose(_Symbol, _Period, desp + 1);
   if(previo <= 0.0) return(false);
   double posicion = (previo - bajo) / rango;
   return(posicion < InpUmbralPosicion);
  }

bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   if(!g_en_pos)
     {
      if(CondicionEntrada(desp))
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      double media = 0.0;
      bool revierte = MediaPrevia(desp, media) && c > media;
      if(g_barras >= InpHoldBars || revierte)
        {
         salida   = true;
         g_en_pos = false;
        }
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CALE_e5f69667: calentamiento sobre ", repasadas, " barras previas (en posicion: ", g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
