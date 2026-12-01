//+------------------------------------------------------------------+
//| VOLA_sp500_4h_78aa1b86.mq5                                       |
//| Port de "Venta de prima de volatilidad realizada en el S&P por   |
//| normalizacion del rango tras jornada de expansion, con entrada    |
//| al dia siguiente".                                                |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA ENTRADA VA DESPLAZADA UNA BARRA, Y LA SALIDA TAMBIEN           |
//|   `entradas = cond.shift(1)`: la condicion se evalua sobre la     |
//|   barra ANTERIOR a la que entra. Y `salida_por_normalizacion` es  |
//|   otro `.shift(1)` sobre su propia condicion. Aqui eso significa  |
//|   mirar la barra 2 en vez de la 1 para ambas.                     |
//|                                                                  |
//| EL PERCENTIL EXCLUYE LA PROPIA BARRA DEL RECUENTO                 |
//|   `(x[:-1] < x[-1]).mean()`: compara con las W-1 anteriores y     |
//|   divide por W-1, no por W. Y usa < estricto.                     |
//|                                                                  |
//| "NORMALIZANDO" ES UNA DISYUNCION, NO UNA CONJUNCION               |
//|   barra alcista O rango menor que el previo. Con Y casi no        |
//|   dispara.                                                        |
//|                                                                  |
//| EL TOPE H CUENTA BARRAS DESDE LA ENTRADA, y la salida por         |
//|   normalizacion se evalua antes de poder reabrir en la misma.     |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpV      = 10;                   // ventana de la volatilidad
input int      InpW      = 81;                   // ventana del percentil
input double   InpQ      = 0.738769437802832;    // percentil que exige expansion
input double   InpQ2     = 0.20585972448442866;  // percentil que da por normalizado
input int      InpH      = 4;                    // tope de barras
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool en_posicion = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Desviacion muestral de los log-retornos de las InpV barras que    |
//| terminan en `desplaz`.                                            |
//+------------------------------------------------------------------+
bool VolReal(const int desplaz, double &salida)
  {
   int n = InpV;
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

//+------------------------------------------------------------------+
//| Percentil de la volatilidad de `desplaz` frente a las InpW-1      |
//| ANTERIORES, contando con < estricto y dividiendo por InpW-1.      |
//+------------------------------------------------------------------+
bool PercentilVol(const int desplaz, double &salida)
  {
   double actual;
   if(!VolReal(desplaz, actual))
      return(false);
   int menores = 0;
   for(int k = 1; k < InpW; k++)   // arranca en 1: la propia queda fuera
     {
      double v;
      if(!VolReal(desplaz + k, v)) return(false);
      if(v < actual) menores++;
     }
   salida = (double)menores / (InpW - 1);
   return(true);
  }

//+------------------------------------------------------------------+
//| "Normalizando" en la barra `desplaz`: alcista O rango menor.      |
//+------------------------------------------------------------------+
bool Normalizando(const int desplaz)
  {
   double c = iClose(_Symbol, _Period, desplaz);
   double o = iOpen(_Symbol,  _Period, desplaz);
   double rango = iHigh(_Symbol, _Period, desplaz) - iLow(_Symbol, _Period, desplaz);
   double rango_prev = iHigh(_Symbol, _Period, desplaz + 1)
                       - iLow(_Symbol, _Period, desplaz + 1);
   return((c > o) || (rango < rango_prev));
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   // Las dos condiciones llevan shift(1): se miran en la barra 2, no en la 1.
   double pct;
   bool hay_pct = PercentilVol(2, pct);

   bool entrada_cruda = hay_pct && pct > InpQ && Normalizando(2);
   bool salida_norm   = hay_pct && pct < InpQ2;

   bool entrada = entrada_cruda;
   bool salida  = false;

   if(en_posicion)
     {
      barras_dentro++;
      if(barras_dentro >= InpH || salida_norm)
        {
         salida = true;
         en_posicion = false;
         barras_dentro = 0;
        }
     }
   if(!en_posicion && !salida && entrada_cruda)
     {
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
