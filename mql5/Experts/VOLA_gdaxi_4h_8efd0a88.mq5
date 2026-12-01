//+------------------------------------------------------------------+
//| VOLA_gdaxi_4h_8efd0a88.mq5                                       |
//| Ruptura tras compresion de las bandas de Bollinger: el ancho de  |
//| banda en su percentil mas bajo y despues un cierre por encima    |
//| del maximo reciente.                                             |
//|                                                                  |
//| EL PERCENTIL DEL ANCHO DIVIDE POR 149, NO POR 150                |
//|   `bb_width.rolling(150).apply(lambda x: (x[:-1] < x[-1]).mean() |
//|   * 100)`: la ventana tiene 150 valores pero la comparacion deja |
//|   fuera el ultimo, asi que la media es sobre 149. Dividir por    |
//|   150 correria el umbral pct_sq = 12,418 y moveria entradas.     |
//|   Ademas es `<` estricto, no `<=`.                               |
//|                                                                  |
//| LA COMPRESION SE MIRA EN LA BARRA ANTERIOR                       |
//|   `squeeze.shift(1)`: la senal de la barra 1 usa el squeeze de   |
//|   la barra 2, para que el propio cierre de ruptura no forme      |
//|   parte de la condicion. Y `prev_high` es el maximo de los 15    |
//|   maximos que TERMINAN en la barra 2: tampoco incluye la 1.      |
//|                                                                  |
//| LA DESVIACION DE BOLLINGER ES ddof=0                             |
//|   `std(ddof=0)` explicito, al reves que en casi todas las demas. |
//|   El ancho queda (upper-lower)/sma = 4*std/sma.                  |
//|                                                                  |
//| EL PRECIO Y EL ATR DEL STOP SALEN DE LA ULTIMA SENAL DE ENTRADA, |
//| NO DE LA POSICION                                                |
//|   `close.where(entries).ffill()` arrastra el cierre de la ultima |
//|   barra con senal aunque el motor no estuviera comprado, y lo    |
//|   mismo `bars_since_entry`. Ese estado se acumula "al pasar", y  |
//|   el tester no dispara OnTick sobre la historia que adelanta:    |
//|   por eso se reconstruye buscando hacia atras, acotado a         |
//|   InpDesde, la ultima barra con senal. La primera real cae en la |
//|   barra 406, asi que el replay del primer tick no encuentra      |
//|   ninguna, que es lo correcto.                                   |
//|                                                                  |
//| `exits = exits & ~entries`: 0 conflictos por construccion.       |
//| 151 entradas y 10.068 salidas crudas, comprobadas contra pandas. |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpBbN      = 15;                  // bb_n
input double   InpPctSq    = 12.418184674216894;  // pct_sq
input int      InpLookback = 150;                 // lookback
input double   InpStopAtr  = 1.8908650811631873;  // stop_atr
input int      InpMaxHold  = 35;                  // max_hold
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

#define VENTANA_ATR 14

CTesisArnes arnes;

//--- Estado arrastrado por el ffill del fuente.
bool     g_tiene  = false;   // ya hubo alguna senal de entrada
double   g_precio = 0.0;     // cierre de la ultima senal
double   g_atr    = 0.0;     // ATR de la ultima senal
int      g_barras = 0;       // bars_since_entry
datetime g_ultima = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE de 14 True Range terminando en `desp`.
bool AtrMedio(const int desp, double &salida)
  {
   int total = VENTANA_ATR + 1;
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
   salida = suma / VENTANA_ATR;
   return(true);
  }

//--- Compresion de la barra `desp`: percentil del ancho de banda dentro de
//--- las ultimas InpLookback barras, por debajo o igual a InpPctSq.
bool Compresion(const int desp, bool &squeeze)
  {
   int total = InpLookback + InpBbN - 1;      // cierres que hacen falta
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total)
      return(false);

   double ancho[];
   ArrayResize(ancho, InpLookback);
   for(int j = 0; j < InpLookback; j++)
     {
      int fin = j + InpBbN - 1;               // ultima barra de esa ventana
      double suma = 0.0;
      for(int k = fin - InpBbN + 1; k <= fin; k++) suma += c[k];
      double media = suma / InpBbN;
      if(media == 0.0) return(false);
      double sc = 0.0;
      for(int k = fin - InpBbN + 1; k <= fin; k++) sc += (c[k] - media) * (c[k] - media);
      //--- ddof=0 y ancho = (sma+2s - (sma-2s)) / sma = 4s/sma.
      ancho[j] = 4.0 * MathSqrt(sc / InpBbN) / media;
     }

   double ultimo = ancho[InpLookback - 1];
   int menores = 0;
   for(int j = 0; j < InpLookback - 1; j++)
      if(ancho[j] < ultimo) menores++;
   //--- El divisor es len(x[:-1]) = InpLookback - 1. Ver la cabecera.
   double rango = (double)menores / (InpLookback - 1) * 100.0;
   squeeze = (rango <= InpPctSq);
   return(true);
  }

//--- `entries` de la barra `desp`: squeeze de la barra anterior y cierre por
//--- encima del maximo de las InpBbN barras que terminan en esa anterior.
bool Entrada(const int desp, bool &senal)
  {
   senal = false;
   bool squeeze = false;
   if(!Compresion(desp + 1, squeeze))
      return(false);

   double h[];
   if(CopyHigh(_Symbol, _Period, desp + 1, InpBbN, h) != InpBbN)
      return(false);

   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0)
      return(false);

   senal = squeeze && (c > h[ArrayMaximum(h)]);
   return(true);
  }

//--- Busca hacia atras la ultima barra con senal de entrada y recupera de
//--- ella el precio, el ATR y las barras transcurridas. Ver la cabecera.
void Reconstruir(void)
  {
   g_tiene  = false;
   g_precio = 0.0;
   g_atr    = 0.0;
   g_barras = 0;
   int viejo = Bars(_Symbol, _Period) - 1;
   for(int d = 2; d <= viejo; d++)
     {
      if(iTime(_Symbol, _Period, d) < InpDesde)
         return;
      bool senal = false;
      //--- Sin ventana suficiente en `d` tampoco la hay mas atras.
      if(!Entrada(d, senal))
         return;
      if(senal)
        {
         double atr = 0.0;
         if(!AtrMedio(d, atr))
            atr = 0.0;
         g_tiene  = true;
         g_precio = iClose(_Symbol, _Period, d);
         g_atr    = atr;
         g_barras = d - 2;               // bars_since_entry en la barra 2
         return;
        }
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- El ffill tiene que venir de la barra inmediatamente anterior.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada = false;
   Entrada(1, entrada);

   //--- Actualiza el arrastre ANTES de evaluar la salida: en pandas
   //--- `bars_since_entry` vale 0 en la propia barra de senal.
   if(entrada)
     {
      double atr = 0.0;
      if(!AtrMedio(1, atr))
         atr = 0.0;
      g_tiene  = true;
      g_precio = iClose(_Symbol, _Period, 1);
      g_atr    = atr;
      g_barras = 0;
     }
   else
      if(g_tiene)
         g_barras++;

   double c1 = iClose(_Symbol, _Period, 1);
   double sma = 0.0;
   bool debajo = Media(1, InpBbN, sma) && (c1 < sma);

   bool stop = g_tiene && (g_atr > 0.0)
               && (c1 < g_precio - InpStopAtr * g_atr);
   bool tiempo = g_tiene && (g_barras >= InpMaxHold);

   bool salida = (debajo || stop || tiempo) && !entrada;   // exits & ~entries

   //--- Conflicto: 0 barras. El fuente ya lo resuelve; la guarda queda.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
