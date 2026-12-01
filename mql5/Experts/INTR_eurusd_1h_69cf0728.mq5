//+------------------------------------------------------------------+
//| INTR_eurusd_1h_69cf0728.mq5                                      |
//| Compra de la sesion debil en el euro 1h: a la hora fija, si el   |
//| retorno de las ultimas barras_sesion barras es negativo y queda  |
//| en la parte baja de su propia distribucion reciente; suelta      |
//| exactamente `hold` barras despues.                               |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL RETORNO DE SESION ES POSICIONAL                               |
//|   `close / close.shift(barras_sesion) - 1`: barras, no horas.    |
//|   Se calcula con la misma division que pandas.                   |
//|                                                                  |
//| EL PERCENTIL ES UN RANGO DEL RETORNO CONTRA SI MISMO             |
//|   `rolling(lookback, min_periods=max(10, lookback // 5))` con    |
//|   `(valid < x[-1]).sum() / (len(valid) - 1) * 100`: cuenta los   |
//|   ESTRICTAMENTE menores entre los no vacios de la ventana, y el  |
//|   denominador es len(valid) - 1. En el arranque de la serie los  |
//|   primeros barras_sesion retornos son NaN y la ventana es mas    |
//|   corta: el port distingue si la copia llega o no al principio,  |
//|   igual que INTR_xauusd_1h_d2013799. Se compara con `<=`.        |
//|                                                                  |
//| LA SALIDA ES LA ENTRADA CRUDA DESPLAZADA hold BARRAS             |
//|   `exit_idx[pos + hold] = True` para TODA entrada cruda, haya o  |
//|   no posicion. Es `exits = entries.shift(hold)`, asi que el port |
//|   no guarda estado: re-evalua la entrada en la barra 1 + hold.   |
//|   Asi no depende del arranque adelantado del tester ni necesita  |
//|   Calentar(). Medido: la distancia minima entre dos entradas     |
//|   crudas es 10 barras (> hold = 5), asi que nunca hay una salida |
//|   pendiente de una entrada ignorada.                             |
//|                                                                  |
//| SIN FLANCO: entries == condicion cruda (1.030 = 1.030).          |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES. La guarda queda.    |
//|                                                                  |
//| LA ENTRADA SE DECIDE EN LA BARRA DE LAS 23 Y SE EJECUTA EN LA    |
//| APERTURA DE LA DE LAS 00:00. Contra el broker real esa barra no  |
//| se opera (decisions/0109): es un resultado de la etapa 2.        |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada  = 23;                  // hora_entrada
input int      InpBarrasSesion = 5;                   // barras_sesion
input double   InpPctDebil     = 46.94729023010648;   // pct_debil (base 100)
input int      InpLookback     = 1044;                // lookback
input int      InpHold         = 5;                   // hold
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Entrada cruda de la barra `desp`. Devuelve falso si la barra no  |
//| existe; `entrada` queda falsa si no hay dato suficiente.          |
//+------------------------------------------------------------------+
bool EntradaEn(const int desp, bool &entrada)
  {
   entrada = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0)
      return(false);

   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.hour != InpHoraEntrada)
      return(true);

   int B    = InpBarrasSesion;
   int L    = InpLookback;
   int minp = (int)MathMax(10, L / 5);

   int disponibles = Bars(_Symbol, _Period) - desp;
   if(disponibles <= B)
      return(true);
   int M = (int)MathMin(L + B, disponibles);

   //--- Orden ascendente: c[M-1] es la barra `desp`.
   double c[];
   if(CopyClose(_Symbol, _Period, desp, M, c) != M)
      return(true);

   double ultimo = c[M - 1] / c[M - 1 - B] - 1.0;
   if(!(ultimo < 0.0))
      return(true);

   //--- Retornos validos desde el indice local B. Si la copia no llega al
   //--- principio de la serie, M = L + B y la ventana son los L ultimos;
   //--- si llega, los anteriores a B son el NaN del shift de pandas.
   int ini = (int)MathMax(B, M - L);
   int n   = M - ini;
   if(n < minp || n < 2)
      return(true);

   int menores = 0;
   for(int k = ini; k < M; k++)
     {
      double r = c[k] / c[k - B] - 1.0;
      if(r < ultimo)
         menores++;
     }
   double pct = (double)menores / (n - 1) * 100.0;

   entrada = (pct <= InpPctDebil);
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = false, salida = false;
   if(!EntradaEn(1, entrada))
      return;
   //--- `exits = entries.shift(hold)`: la entrada cruda de hace hold barras.
   EntradaEn(1 + InpHold, salida);

   //--- Conflicto: 0 barras medidas. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
