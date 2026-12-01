//+------------------------------------------------------------------+
//| CALE_sp500_4h_1b26a79a.mq5                                       |
//| Calendario semanal en el S&P 4h: compra la primera barra del     |
//| martes y la del miercoles (dias_entrada = 2) si la semana        |
//| anterior cerro por debajo de su media de ventana_ma semanas;     |
//| suelta hold_bars barras despues de cada entrada cruda.           |
//|                                                                  |
//| LA SEMANA ES LA DE PANDAS to_period("W"): LUNES A DOMINGO        |
//|   weekly_close = ultimo cierre de cada semana con barras. La     |
//|   media es rolling(ventana_ma, min_periods=ventana_ma) sobre esas|
//|   semanas, y la condicion (cierre < media) se desplaza UNA       |
//|   semana por posicion: en la semana N se usa la de la N-1. Sin   |
//|   media (menos de ventana_ma semanas) la condicion es falsa.     |
//|   El port recorre hacia atras desde la barra que decide: cada    |
//|   cambio de semana da el ultimo cierre de la semana anterior.    |
//|                                                                  |
//| "PRIMERA BARRA DEL DIA" ES POR DIA NATURAL DEL INDICE            |
//|   dates[i] != dates[i-1]; la primera barra del archivo cuenta.   |
//|                                                                  |
//| LA SALIDA ES entries.shift(hold_bars), POR POSICION              |
//|   Se recalcula la entrada cruda de la barra desp + hold_bars:    |
//|   sin estado, sin Calentar(). Cada entrada cruda genera su       |
//|   salida aunque el motor la haya ignorado por estar dentro.      |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES. La guarda queda.    |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDiasEntrada = 2;    // dias_entrada: 0 lunes, 1 lunes-martes, 2 martes-miercoles
input int      InpVentanaMa   = 12;   // ventana_ma (semanas)
input int      InpHoldBars    = 4;    // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_RETROCESO 5000

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//--- Lunes de la semana de `t`. El 1 de enero de 1970 fue jueves: +3.
datetime LunesDe(const datetime t)
  {
   long dias = (long)t / 86400;
   long semana = (dias + 3) / 7;
   return((datetime)((semana * 7 - 3) * 86400));
  }

int DiaPandas(const datetime t)
  {
   MqlDateTime st;
   TimeToStruct(t, st);
   return((st.day_of_week + 6) % 7);      // 0 = lunes
  }

bool DiaValido(const int dow)
  {
   if(InpDiasEntrada <= 0) return(dow == 0);
   if(InpDiasEntrada == 1) return(dow == 0 || dow == 1);
   return(dow == 1 || dow == 2);
  }

//--- condition_prev_below_ma de la semana de la barra `desp`: el cierre de
//--- la semana N-1 por debajo de la media de las ventana_ma semanas N-ventana_ma..N-1.
bool SemanaPreviaBajoMedia(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0 || InpVentanaMa < 1) return(false);
   datetime actual = LunesDe(t);
   double suma = 0.0, ultimo = 0.0;
   int n = 0;
   for(int s = desp + 1; s < desp + MAX_RETROCESO && n < InpVentanaMa; s++)
     {
      datetime ts = iTime(_Symbol, _Period, s);
      if(ts == 0) break;
      datetime ls = LunesDe(ts);
      if(ls != actual)
        {
         double c = iClose(_Symbol, _Period, s);   // ultima barra de esa semana
         if(n == 0) ultimo = c;
         suma += c;
         n++;
         actual = ls;
        }
     }
   if(n < InpVentanaMa) return(false);           // media NaN: condicion falsa
   return(ultimo < suma / InpVentanaMa);
  }

//--- entries del fuente en la barra `desp`.
bool EntradaCruda(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   if(!DiaValido(DiaPandas(t))) return(false);
   datetime previa = iTime(_Symbol, _Period, desp + 1);
   if(previa != 0 && DiaDe(previa) == DiaDe(t)) return(false);   // no es la primera del dia
   return(SemanaPreviaBajoMedia(desp));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = EntradaCruda(1);
   bool salida  = EntradaCruda(1 + InpHoldBars);   // entries.shift(hold_bars)

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
