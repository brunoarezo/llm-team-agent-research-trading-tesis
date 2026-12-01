//+------------------------------------------------------------------+
//| INTR_audusd_1h_bb41f64d.mq5                                      |
//| Compra de la barra de agotamiento de actividad de tics en el     |
//| dolar australiano 1h: volumen bajo, vela bajista, cierre en el   |
//| tercio inferior.                                                 |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 18 VECES                     |
//|   La entrada es la mascara CRUDA (2.434 candidatas para 1.695    |
//|   operaciones) y la salida sale de una maquina de estados propia |
//|   del fuente que NO es la del motor: tras salir hace `continue`, |
//|   pero la entrada cruda de esa barra queda emitida igual. En     |
//|   esas 18 barras el motor no abre ni cierra, mientras la maquina |
//|   del fuente ya se cree plana. El port replica la maquina tal    |
//|   cual, independiente de arnes.Abierto(), y deja que la guarda   |
//|   reproduzca lo que hizo el motor.                               |
//|                                                                  |
//| EL PERCENTIL DE VOLUMEN ES UN RANGO ESTRICTO SOBRE 112 PREVIAS   |
//|   `rolling(vol_n + 1).apply((x[:-1] < x[-1]).mean() * 100)`:    |
//|   porcentaje de las 112 barras anteriores con volumen            |
//|   ESTRICTAMENTE menor que el de la actual; hacen falta 113       |
//|   barras. Se compara con `<= pct_vol`. Volumen de tics.          |
//|                                                                  |
//| RANGO CERO = SIN SENAL                                           |
//|   `(high - low).replace(0, nan)`: una barra plana no puede ser   |
//|   de agotamiento, porque la posicion del cierre es NaN.          |
//|                                                                  |
//| EL STOP ES -inf SIN ATR y se compara con el CIERRE, estricto:    |
//|   `close < entry - stop_atr * atr14`. El objetivo es que el      |
//|   cierre supere el MAXIMO de la barra de entrada, y el plazo,    |
//|   `bars_held >= hold_bars`. El ATR de 14 es fijo.                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVolN     = 112;                   // vol_n
input double   InpPctVol   = 16.852222587837247;    // pct_vol
input int      InpHoldBars = 8;                     // hold_bars
input double   InpStopAtr  = 2.0948110680885335;    // stop_atr
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define ATR_FIJO 14

CTesisArnes arnes;

//--- La maquina de estados del FUENTE, no la del motor.
bool   dentro = false;
double p_ent  = 0.0;
double h_ent  = 0.0;
double stop   = 0.0;
bool   hay_stop = false;
int    barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

//+------------------------------------------------------------------+
//| Porcentaje de las InpVolN barras anteriores a la 1 con volumen   |
//| de tics estrictamente menor que el de la 1.                       |
//+------------------------------------------------------------------+
bool PercentilVolumen(double &salida)
  {
   int total = InpVolN + 1;
   long v[];
   if(CopyTickVolume(_Symbol, _Period, 1, total, v) != total) return(false);
   long actual = v[total - 1];
   int menores = 0;
   for(int k = 0; k < total - 1; k++)
      if(v[k] < actual) menores++;
   salida = 100.0 * menores / InpVolN;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double o1 = iOpen(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   if(c1 <= 0.0 || o1 <= 0.0 || h1 <= 0.0 || l1 <= 0.0)
      return;

   //--- Entrada CRUDA: agotamiento.
   double pct = 0.0;
   bool hay_pct = PercentilVolumen(pct);
   bool bajista = (c1 < o1);
   double rango = h1 - l1;
   bool tercio_bajo = (rango != 0.0) && (((c1 - l1) / rango) <= (1.0 / 3.0));
   bool entrada = hay_pct && (pct <= InpPctVol) && bajista && tercio_bajo;

   //--- Salida: la maquina de estados del fuente.
   bool salida = false;
   if(dentro)
     {
      barras++;
      bool golpe    = hay_stop && (c1 < stop);
      bool objetivo = (c1 > h_ent);
      bool tiempo   = barras >= InpHoldBars;
      if(golpe || objetivo || tiempo)
        {
         salida = true; dentro = false;
         p_ent = 0.0; h_ent = 0.0; stop = 0.0; hay_stop = false; barras = 0;
        }
     }
   else if(entrada)
     {
      //--- El `continue` del fuente: en la barra de salida no se re-entra.
      dentro = true;
      p_ent = c1; h_ent = h1; barras = 0;
      double atr = 0.0;
      hay_stop = AtrSimple(1, ATR_FIJO, atr);
      stop = hay_stop ? (p_ent - InpStopAtr * atr) : 0.0;   // sin ATR: -inf
     }

   //--- Conflicto: 18 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
