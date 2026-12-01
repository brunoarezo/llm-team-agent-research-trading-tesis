//+------------------------------------------------------------------+
//| VOLA_xauusd_2h_8553944a.mq5                                      |
//| Port de "Prima de volatilidad realizada por compresion de rango  |
//| en el oro: compra del regimen tranquilo".                         |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA VOLATILIDAD LLEVA UN shift(1) Y LOS UMBRALES NO OTRO           |
//|   `vol_real` se calcula sobre las n_vol barras que terminan en la |
//|   ANTERIOR, y los cuantiles se toman sobre esa serie ya           |
//|   desplazada. Aplicar el desplazamiento dos veces atrasaria los   |
//|   umbrales una barra de mas.                                      |
//|                                                                  |
//| LOS DOS UMBRALES SON CUANTILES DE LA PROPIA VOLATILIDAD           |
//|   `.quantile(0.20)` y `.quantile(0.61)` sobre las ultimas 85      |
//|   volatilidades, con la interpolacion lineal de pandas.           |
//|                                                                  |
//| LA SALIDA POR VOLATILIDAD USA LA MISMA SERIE DESPLAZADA           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNVol     = 21;                    // ventana de la volatilidad
input int      InpNVentana = 85;                    // ventana de los cuantiles
input double   InpPctBajo  = 0.20088548296596714;   // cuantil de entrada
input double   InpPctAlto  = 0.6130033446698613;    // cuantil de salida
input int      InpHoldBars = 12;                    // tope de barras
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

bool en_posicion = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Volatilidad YA DESPLAZADA de la barra `desplaz`: desviacion       |
//| muestral de los log-retornos de las InpNVol barras que terminan   |
//| en `desplaz + 1`.                                                 |
//+------------------------------------------------------------------+
bool VolDesplazada(const int desplaz, double &salida)
  {
   int n = InpNVol;
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz + 1, n + 1, c) != n + 1)
      return(false);
   double r[];
   ArrayResize(r, n);
   double suma = 0.0;
   for(int i = 0; i < n; i++)
     {
      if(c[i] <= 0.0 || c[i + 1] <= 0.0) return(false);
      r[i] = MathLog(c[i + 1] / c[i]);
      suma += r[i];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int i = 0; i < n; i++) acum += (r[i] - media) * (r[i] - media);
   salida = MathSqrt(acum / (n - 1));
   return(true);
  }

//+------------------------------------------------------------------+
//| Cuantiles de las InpNVentana volatilidades que terminan en 1.     |
//+------------------------------------------------------------------+
bool Cuantiles(double &bajo, double &alto)
  {
   double v[];
   ArrayResize(v, InpNVentana);
   for(int k = 0; k < InpNVentana; k++)
      if(!VolDesplazada(1 + k, v[k])) return(false);
   ArraySort(v);
   int n = InpNVentana;
   for(int paso = 0; paso < 2; paso++)
     {
      double q = (paso == 0) ? InpPctBajo : InpPctAlto;
      double pos = q * (n - 1);
      int    b = (int)MathFloor(pos);
      double val = (b >= n - 1) ? v[n - 1] : v[b] + (pos - b) * (v[b + 1] - v[b]);
      if(paso == 0) bajo = val; else alto = val;
     }
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double vol, bajo, alto;
   bool hay_vol = VolDesplazada(1, vol);
   bool hay_cua = Cuantiles(bajo, alto);
   bool valido  = hay_vol && hay_cua;

   bool entrada = false;
   bool salida  = false;

   if(en_posicion)
     {
      barras_dentro++;
      bool por_vol = valido && vol > alto;
      if(por_vol || barras_dentro >= InpHoldBars)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
        }
     }
   else
      if(valido && vol < bajo)
        {
         entrada = true;
         en_posicion = true;
         barras_dentro = 0;
        }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
