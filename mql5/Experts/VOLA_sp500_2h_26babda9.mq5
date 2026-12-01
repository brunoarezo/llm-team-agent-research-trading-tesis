//+------------------------------------------------------------------+
//| VOLA_sp500_2h_26babda9.mq5                                       |
//| Port de "Prima de volatilidad realizada por compresion de rango  |
//| en el S&P 500: compra del regimen tranquilo".                     |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| AQUI LA VOLATILIDAD NO LLEVA shift(1)                             |
//|   A diferencia de su hermana en oro, `vol` se calcula sobre las   |
//|   n_vol barras que TERMINAN en la que decide. Son dos estrategias |
//|   parecidas con un detalle distinto, y copiarlo de la otra mete   |
//|   un desfase de una barra en todo.                                |
//|                                                                  |
//| LOS UMBRALES SON CUANTILES, Y EL RANGO PERCENTIL NO SE USA        |
//|   `vol_pct_rank` se calcula en indicators y no aparece en ninguna |
//|   condicion: las senales solo miran `umbral_bajo` y `umbral_alto`,|
//|   que son cuantiles de la propia volatilidad. Portar el percentil |
//|   seria portar codigo muerto.                                     |
//|                                                                  |
//| LOS PORCENTAJES VIENEN EN BASE 100                                |
//|   p_bajo = 37,94 y p_alto = 52,30 se dividen por 100 antes de     |
//|   usarse como cuantil.                                            |
//|                                                                  |
//| MASCARAS PURAS: la salida tambien mira la media de tendencia.     |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNVol     = 10;                   // ventana de la volatilidad
input int      InpNRanking = 95;                   // ventana de los cuantiles
input double   InpPBajo    = 37.941859280621586;   // percentil de entrada (base 100)
input double   InpPAlto    = 52.29802099823679;    // percentil de salida (base 100)
input int      InpNTend    = 35;                   // media de tendencia
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Desviacion muestral de los log-retornos de las InpNVol barras que |
//| TERMINAN en `desplaz`. Sin desplazamiento extra.                  |
//+------------------------------------------------------------------+
bool Vol(const int desplaz, double &salida)
  {
   int n = InpNVol;
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, n + 1, c) != n + 1)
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

bool Cuantiles(double &bajo, double &alto)
  {
   double v[];
   ArrayResize(v, InpNRanking);
   for(int k = 0; k < InpNRanking; k++)
      if(!Vol(1 + k, v[k])) return(false);
   ArraySort(v);
   int n = InpNRanking;
   for(int paso = 0; paso < 2; paso++)
     {
      double q = ((paso == 0) ? InpPBajo : InpPAlto) / 100.0;
      double pos = q * (n - 1);
      int    b = (int)MathFloor(pos);
      double val = (b >= n - 1) ? v[n - 1] : v[b] + (pos - b) * (v[b + 1] - v[b]);
      if(paso == 0) bajo = val; else alto = val;
     }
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

   double vol, bajo, alto, media;
   bool hay_vol   = Vol(1, vol);
   bool hay_cua   = Cuantiles(bajo, alto);
   bool hay_media = MediaCierres(1, InpNTend, media);
   bool valido    = hay_vol && hay_cua && hay_media;

   bool entrada = valido && vol < bajo && cierre > media;
   bool salida  = valido && (vol > alto || cierre < media);

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
