//+------------------------------------------------------------------+
//| MEAN_ndx_4h_17096d0f.mq5                                         |
//| Port de "Provision de liquidez al Nasdaq tras caida acumulada de |
//| varias barras normalizada por el rango tipico".                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA VOLATILIDAD ES DE RETORNOS SIMPLES, NO LOGARITMICOS            |
//|   `close.pct_change()`, no `log(close/close.shift(1))`. Son casi  |
//|   iguales en barras tranquilas y divergen justo en las caidas     |
//|   grandes, que es donde esta estrategia decide.                   |
//|                                                                  |
//| EL OBJETIVO SE CONGELA AL ENTRAR                                  |
//|   `target_level = roll_max_prev[i]` en la barra de entrada, y no  |
//|   se recalcula despues. Recalcularlo cada barra mueve el objetivo |
//|   y cambia todas las salidas.                                     |
//|                                                                  |
//| EL MAXIMO DE REFERENCIA EXCLUYE LA BARRA DE LA ENTRADA            |
//|   `close.rolling(n_caida).max().shift(1)`: barras 2..n_caida+1.   |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCaida   = 5;                    // barras de la caida
input int      InpNVol     = 24;                   // ventana de la volatilidad
input double   InpKEntrada = 0.740850533780623;    // caida normalizada que dispara
input int      InpHoldMax  = 14;                   // tope de barras
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

bool   en_posicion = false;
double objetivo    = 0.0;
int    barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Desviacion muestral de los retornos SIMPLES de las `InpNVol`      |
//| barras que terminan en `desplaz`.                                 |
//+------------------------------------------------------------------+
bool VolSimple(const int desplaz, double &salida)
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
      if(c[i] == 0.0) return(false);
      r[i] = c[i + 1] / c[i] - 1.0;   // pct_change, no logaritmo
      suma += r[i];
     }
   double media = suma / n;
   double acum = 0.0;
   for(int i = 0; i < n; i++) acum += (r[i] - media) * (r[i] - media);
   salida = MathSqrt(acum / (n - 1));
   return(true);
  }

bool MaxCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   double cierre_k = iClose(_Symbol, _Period, 1 + InpNCaida);
   if(cierre == 0.0 || cierre_k == 0.0)
      return;

   double vol1, nivel;
   bool hay_vol = VolSimple(1, vol1) && vol1 > 0.0;
   // `.shift(1)`: el maximo excluye la barra que decide.
   bool hay_nivel = MaxCierres(2, InpNCaida, nivel);

   double norm = 0.0;
   if(hay_vol)
     {
      double cum = cierre / cierre_k - 1.0;
      norm = cum / (vol1 * MathSqrt((double)InpNCaida));
     }

   bool entrada = false;
   bool salida  = false;

   if(!en_posicion)
     {
      if(hay_vol && hay_nivel && norm < -InpKEntrada)
        {
         entrada = true;
         en_posicion = true;
         objetivo = nivel;      // congelado en la entrada
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      if(cierre > objetivo || barras_dentro >= InpHoldMax)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
        }
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
