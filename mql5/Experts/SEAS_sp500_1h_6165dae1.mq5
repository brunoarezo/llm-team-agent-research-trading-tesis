//+------------------------------------------------------------------+
//| SEAS_sp500_1h_6165dae1.mq5                                       |
//| Port de "Continuacion del cierre americano: prima overnight del  |
//| S&P 500 condicionada a fuerza del ultimo tramo diurno".           |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA DESPLAZADA, SIN MAS                       |
//|   `exits = entries.shift(hold_bars)`. No hay maquina de estados, |
//|   ni stop, ni condicion de mercado: la salida de una entrada cae |
//|   exactamente 24 barras despues, pase lo que pase.                |
//|                                                                  |
//|   El port solo necesita recordar si hubo entrada hace 24 barras. |
//|   Se lleva con un buffer circular de 24 casillas.                 |
//|                                                                  |
//|   Consecuencia: la mascara de salida se enciende aunque el motor |
//|   no estuviera dentro —porque la entrada de hace 24 barras cayo  |
//|   con posicion ya abierta—. El arnes solo cierra si hay posicion,|
//|   igual que el motor.                                             |
//|                                                                  |
//| EL RANGO INCLUYE LA BARRA QUE DECIDE                              |
//|   `high.rolling(n_barras).max()` sin shift: las 4 barras que     |
//|   TERMINAN en la actual. Es causal y a la vez incluye la barra   |
//|   cuyo cierre se esta evaluando, que es justo lo que hace que    |
//|   `rel_pos` mida "donde cerro dentro de su propio tramo".         |
//|                                                                  |
//| RANGO CERO NO ES POSICION CERO: ES NaN                            |
//|   `rng.replace(0, np.nan)`. Cuatro barras planas dan rango nulo, |
//|   y ahi `rel_pos` es NaN y la comparacion falla. Ademas la       |
//|   entrada exige `rng > 0` por separado.                           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraCierre   = 16;                  // hora del cierre de contado (hora_cierre)
input int      InpNBarras      = 4;                   // barras del tramo (n_barras)
input double   InpUmbralCierre = 0.8320178222279936;  // posicion minima del cierre (umbral_cierre)
input int      InpHoldBars     = 24;                  // barras hasta la salida (hold_bars)
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

#define MAX_HOLD 64

CTesisArnes arnes;

// Buffer circular con las ultimas `hold_bars` entradas.
bool historial[MAX_HOLD];
int  cursor = 0;

int OnInit()
  {
   for(int i = 0; i < MAX_HOLD; i++) historial[i] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   if(t == 0 || cierre == 0.0)
      return;

   MqlDateTime d;
   TimeToStruct(t, d);

   // Rango de las n_barras que TERMINAN en la barra 1, ella incluida.
   double h[], l[];
   bool hay_rango = (CopyHigh(_Symbol, _Period, 1, InpNBarras, h) == InpNBarras)
                    && (CopyLow(_Symbol, _Period, 1, InpNBarras, l) == InpNBarras);

   bool entrada = false;
   if(hay_rango)
     {
      double alto = h[ArrayMaximum(h)];
      double bajo = l[ArrayMinimum(l)];
      double rango = alto - bajo;
      if(rango > 0.0)                       // rango nulo -> NaN -> sin entrada
        {
         double rel = (cierre - bajo) / rango;
         entrada = (d.hour == InpHoraCierre) && rel > InpUmbralCierre;
        }
     }

   // `exits = entries.shift(hold_bars)`: la de hace exactamente hold_bars.
   int atras = (cursor - InpHoldBars + MAX_HOLD * 2) % MAX_HOLD;
   bool salida = historial[atras];

   historial[cursor] = entrada;
   cursor = (cursor + 1) % MAX_HOLD;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
