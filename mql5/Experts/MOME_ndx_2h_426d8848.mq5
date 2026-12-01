//+------------------------------------------------------------------+
//| MOME_ndx_2h_426d8848.mq5                                         |
//| Port de "Continuacion de la ruptura del maximo de veinte dias en |
//| el Nasdaq 100 con filtro de participacion por volumen de tics".   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| CASI TODO VA DESPLAZADO UNA BARRA, PERO EL VOLUMEN DE LA RAZON NO |
//|   `vol_avg` es la media del volumen DESPLAZADO, y `vol_ratio` es  |
//|   el volumen de la barra ACTUAL dividido por esa media. Desplazar |
//|   tambien el numerador convierte el filtro en otra cosa.          |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS                                          |
//|   `df["volume"]` viene del parquet, que guarda volumen de tics.   |
//|   En MQL5 eso es `iTickVolume`, no `iRealVolume` —que ademas casi |
//|   siempre vale cero en indices por CFD.                           |
//|                                                                  |
//| EL ATR ES DE 20 BARRAS Y ESTA FIJO EN EL FUENTE                   |
//|   No es un parametro: esta escrito como 20 dentro de indicators.  |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpBreakoutWindow = 23;                  // canal de ruptura
input double   InpVolMult        = 2.145559069207395;   // veces el volumen medio
input int      InpVolWindow      = 19;                  // ventana del volumen medio
input int      InpExitWindow     = 6;                   // canal de salida
input double   InpStopAtr        = 1.9819069927452715;  // trailing en ATR
input string   InpSalida         = "trades_mt5.csv";
input datetime InpDesde          = D'2018.01.01';
input datetime InpHasta          = D'2026.05.09';

// Fijo en el fuente, no es un parametro de la estrategia.
#define ATR_BARRAS 20

CTesisArnes arnes;

bool   en_posicion = false;
double mas_alto    = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| ATR simple sobre las 20 barras que terminan en `desplaz`.         |
//+------------------------------------------------------------------+
bool AtrSimple(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);
   double suma = 0.0;
   for(int i = 1; i < n; i++)
      suma += MathMax(h[i] - l[i],
                      MathMax(MathAbs(h[i] - c[i - 1]), MathAbs(l[i] - c[i - 1])));
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double maximo = iHigh(_Symbol,  _Period, 1);
   if(cierre == 0.0)
      return;

   // Canal de entrada: `high.shift(1).rolling(w).max()` -> barras 2..w+1.
   double h[];
   if(CopyHigh(_Symbol, _Period, 2, InpBreakoutWindow, h) != InpBreakoutWindow)
      return;
   double canal_alto = h[ArrayMaximum(h)];

   // Canal de salida: `low.shift(1).rolling(w).min()`.
   double l[];
   if(CopyLow(_Symbol, _Period, 2, InpExitWindow, l) != InpExitWindow)
      return;
   double canal_bajo = l[ArrayMinimum(l)];

   // Volumen medio DESPLAZADO, razon contra el volumen de la barra actual.
   long v[];
   if(CopyTickVolume(_Symbol, _Period, 2, InpVolWindow, v) != InpVolWindow)
      return;
   double suma_vol = 0.0;
   for(int i = 0; i < InpVolWindow; i++) suma_vol += (double)v[i];
   double vol_medio = suma_vol / InpVolWindow;
   if(vol_medio == 0.0)
      return;
   double razon_vol = (double)iTickVolume(_Symbol, _Period, 1) / vol_medio;

   // ATR desplazado una barra: `true_range.shift(1).rolling(20).mean()`.
   double atr;
   if(!AtrSimple(2, ATR_BARRAS, atr))
      return;

   bool entrada = false;
   bool salida  = false;

   if(!en_posicion)
     {
      if(cierre > canal_alto && razon_vol > InpVolMult)
        {
         entrada = true;
         en_posicion = true;
         mas_alto = maximo;
        }
     }
   else
     {
      if(maximo > mas_alto)
         mas_alto = maximo;
      bool por_canal = cierre < canal_bajo;
      bool por_stop  = cierre < (mas_alto - InpStopAtr * atr);
      if(por_canal || por_stop)
        {
         salida = true;
         en_posicion = false;
        }
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
