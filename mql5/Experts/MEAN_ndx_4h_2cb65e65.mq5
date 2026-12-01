//+------------------------------------------------------------------+
//| MEAN_ndx_4h_2cb65e65.mq5                                         |
//| Port de "Prima de iliquidez del retroceso profundo en ndx 4h:    |
//| compra del descuento contra la banda inferior de ATR con         |
//| tendencia larga intacta".                                        |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA ENTRADA NO ES EL FLANCO: ES LA CONDICION ENTERA, CADA BARRA   |
//|   El fuente escribe `condition & ~condition.shift(1).fillna(F)`, |
//|   pero con pandas 3 el `shift` deja la serie en dtype object y   |
//|   `~` sobre object devuelve -1/-2 (ambos verdaderos): medido     |
//|   sobre los datos, `entries == condition` en las 12.687 barras   |
//|   (1.301 entradas crudas; el flanco real serian 223). El port    |
//|   replica lo que el motor ejecuto, no lo que el fuente quiso:    |
//|   `entrada = Condicion(1)`, sin mirar la barra 2. La version     |
//|   anterior con flanco daba 89,55% de salidas coincidentes: en    |
//|   las barras de conflicto (condicion activa varias barras) veia  |
//|   `entrada=false`, saltaba la guarda y cerraba donde el motor no |
//|   cierra.                                                        |
//|                                                                  |
//| LA MAQUINA DE ESTADOS DE LA SALIDA NO TIENE else                 |
//|   El bucle comprueba la salida y DESPUES, sin `else`, la         |
//|   entrada: una barra que cierra el seguimiento puede reabrirlo   |
//|   en el acto. `siguiendo` es el `in_position` del fuente, no el  |
//|   estado del arnes, y se replica tal cual.                       |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 16 VECES                     |
//|   Medido sobre las mascaras crudas. El motor NO abre ni cierra   |
//|   en esas barras; la maquina de estados del fuente, en cambio,   |
//|   si reabre. Por eso los dos estados se llevan por separado.     |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, CON n+1 BARRAS            |
//|   `tr.rolling(atr_n).mean()`. El TR de la primera barra de la    |
//|   serie en pandas es H-L (sin cierre previo); aqui se piden n+1  |
//|   barras y ese unico caso cae dentro del calentamiento de 246 de |
//|   la tendencia, asi que no cambia ninguna senal.                 |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>

input int      InpMaN     = 42;                  // media de la banda (ma_n)
input int      InpAtrN    = 27;                  // ventana del ATR (atr_n)
input double   InpKAtr    = 1.682070440908808;   // multiplo de ATR (k_atr)
input int      InpTrendMa = 246;                 // media de tendencia (trend_ma)
input int      InpMaxHold = 22;                  // tope de barras en posicion (max_hold)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

// `in_position` del fuente. NO es "hay posicion abierta" en el arnes.
bool siguiendo     = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool MediaCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE de `n` true ranges terminando en `desp`.
bool MediaTr(const int desp, const int n, double &salida)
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

//--- `condition` del fuente en la barra `desp`: NaN -> falso.
bool Condicion(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c == 0.0) return(false);
   double ma, trend, atr;
   if(!MediaCierres(desp, InpMaN, ma))     return(false);
   if(!MediaCierres(desp, InpTrendMa, trend)) return(false);
   if(!MediaTr(desp, InpAtrN, atr))        return(false);
   double banda_inferior = ma - InpKAtr * atr;
   return((c < banda_inferior) && (ma > trend));
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   // Entrada cruda: la condicion entera, NO el flanco (ver cabecera).
   bool entrada = Condicion(1);

   // Salida: la maquina de estados del fuente.
   bool salida = false;
   if(siguiendo)
     {
      barras_dentro++;                       // = i - entry_idx
      double ma;
      bool recuperado = MediaCierres(1, InpMaN, ma) && (cierre >= ma);
      bool agotado    = barras_dentro >= InpMaxHold;
      if(recuperado || agotado)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }

   // Sin `else`: la barra que cierra puede reabrir el seguimiento.
   if(!siguiendo && entrada)
     {
      siguiendo = true;
      barras_dentro = 0;
     }

   //--- Conflicto: 16 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
