//+------------------------------------------------------------------+
//| TREN_ndx_2h_d01c102c.mq5                                         |
//| Port de "Continuacion de tendencia por ruptura de volatilidad en |
//| el Nasdaq 100".                                                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA SALIDA SE EVALUA ANTES QUE LA ENTRADA, Y CORTA LA BARRA        |
//|   El bucle del fuente hace `continue` tras salir: en la barra en  |
//|   que cierra no vuelve a entrar aunque la senal este puesta.      |
//|                                                                  |
//| DOS VENTANAS DISTINTAS PARA EL MISMO `n`                          |
//|   `range_ratio` INCLUYE la barra que decide; `breakout_level` y   |
//|   `vol_avg_prior` la EXCLUYEN (`.shift(1)`). Igualarlas mete un   |
//|   desfase de una barra en la mitad de las condiciones.            |
//|                                                                  |
//| EL PERCENTIL ES EL DE PANDAS, CON INTERPOLACION LINEAL            |
//|   `.quantile(q)` ordena la ventana y interpola entre los dos      |
//|   vecinos de la posicion `q*(N-1)`. Tomar el elemento mas cercano |
//|   da otro umbral en la mayoria de las barras.                     |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS, como en todo el parquet.                |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpN        = 39;                    // ventana de compresion
input double   InpCompPct  = 0.4904428695232311;    // percentil que exige compresion
input double   InpVolMult  = 1.347519165880533;     // veces el volumen medio
input double   InpAtrMult  = 2.8260851912584184;    // trailing en ATR
input int      InpMaxHold  = 5;                     // tope de barras en posicion
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define VENTANA_PERCENTIL 250

CTesisArnes arnes;

bool   en_posicion = false;
int    barras_dentro = 0;
double maximo_corrido = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Amplitud de las `InpN` barras que TERMINAN en `desplaz`,          |
//| normalizada por el cierre de esa misma barra.                     |
//+------------------------------------------------------------------+
bool RazonRango(const int desplaz, double &salida)
  {
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desplaz, InpN, h) != InpN) return(false);
   if(CopyLow(_Symbol,  _Period, desplaz, InpN, l) != InpN) return(false);
   double cierre = iClose(_Symbol, _Period, desplaz);
   if(cierre == 0.0) return(false);
   salida = (h[ArrayMaximum(h)] - l[ArrayMinimum(l)]) / cierre;
   return(true);
  }

//+------------------------------------------------------------------+
//| Cuantil con la interpolacion lineal de pandas.                    |
//+------------------------------------------------------------------+
double CuantilLineal(double &v[], const double q)
  {
   int n = ArraySize(v);
   ArraySort(v);
   double pos = q * (n - 1);
   int    bajo = (int)MathFloor(pos);
   double frac = pos - bajo;
   if(bajo >= n - 1) return(v[n - 1]);
   return(v[bajo] + frac * (v[bajo + 1] - v[bajo]));
  }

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
                      MathMax(MathAbs(h[i] - c[i-1]), MathAbs(l[i] - c[i-1])));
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

   double atr;
   bool hay_atr = AtrSimple(1, InpN, atr);

   // --- las cuatro condiciones de entrada ----------------------------
   double razon, percentil = 0.0, nivel_ruptura, razon_vol;
   bool hay_razon = RazonRango(1, razon);

   bool hay_percentil = false;
   if(hay_razon)
     {
      double serie[];
      ArrayResize(serie, VENTANA_PERCENTIL);
      hay_percentil = true;
      for(int k = 0; k < VENTANA_PERCENTIL; k++)
         if(!RazonRango(1 + k, serie[k])) { hay_percentil = false; break; }
      if(hay_percentil)
         percentil = CuantilLineal(serie, InpCompPct);
     }

   // Nivel de ruptura y volumen medio: las `InpN` barras PREVIAS (barras 2..).
   double h[];
   bool hay_nivel = (CopyHigh(_Symbol, _Period, 2, InpN, h) == InpN);
   if(hay_nivel) nivel_ruptura = h[ArrayMaximum(h)];

   long v[];
   bool hay_vol = (CopyTickVolume(_Symbol, _Period, 2, InpN, v) == InpN);
   if(hay_vol)
     {
      double suma = 0.0;
      for(int i = 0; i < InpN; i++) suma += (double)v[i];
      double medio = suma / InpN;
      if(medio == 0.0) hay_vol = false;
      else razon_vol = (double)iTickVolume(_Symbol, _Period, 1) / medio;
     }

   bool entrada = false;
   bool salida  = false;

   // --- salida primero, y corta la barra (el `continue` del fuente) --
   if(en_posicion)
     {
      if(maximo > maximo_corrido)
         maximo_corrido = maximo;
      barras_dentro++;
      // Sin ATR el stop queda en -inf: nunca dispara, pero el tope sigue.
      bool stop   = hay_atr && cierre < (maximo_corrido - InpAtrMult * atr);
      bool tiempo = barras_dentro >= InpMaxHold;
      if(stop || tiempo)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
         maximo_corrido = 0.0;
        }
     }
   else
      if(hay_razon && hay_percentil && hay_nivel && hay_vol
         && razon < percentil          // el rango esta comprimido
         && cierre > nivel_ruptura      // y rompe el maximo previo
         && razon_vol > InpVolMult)     // con participacion
        {
         entrada = true;
         en_posicion = true;
         barras_dentro = 0;
         maximo_corrido = maximo;
        }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
