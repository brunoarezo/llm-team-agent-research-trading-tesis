//+------------------------------------------------------------------+
//| SEGU_xauusd_4h_38e472ef.mq5                                      |
//| Port de "Ruptura Donchian de largo plazo en oro (estilo Turtle)" |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| SE ABRE LARGO EN TODA SENAL, TAMBIEN EN LAS QUE EL PYTHON        |
//| LLAMA CORTAS                                                     |
//|   La maquina de estados de abajo reproduce el `position = -1` del |
//|   fuente porque las transiciones dependen de el, pero el motor    |
//|   propio recibe dos series booleanas sin direccion y abre LARGO   |
//|   en cada entrada. Un port que abriera cortos divergiria en la    |
//|   mitad de las operaciones. No es un error que haya que arreglar: |
//|   es lo que la estrategia aprobada de verdad hace (decisions/0061)|
//|                                                                  |
//| NADA DE iATR                                                     |
//|   El ATR de la estrategia es media SIMPLE del True Range.        |
//|   `iATR` usa suavizado de Wilder y nunca coincide barra a barra.  |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpChannelEntry = 71;             // canal de entrada
input int      InpChannelExit  = 43;             // canal de salida
input int      InpAtrPeriod    = 20;             // periodo del ATR
input double   InpAtrMult      = 4.419959917818226; // multiplo del trailing
input string   InpSalida       = "trades_mt5.csv";  // se escribe en Common/Files
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

CTesisArnes arnes;

// Estado de la maquina, exactamente el del bucle de Python.
int    posicion = 0;      // 0 sin posicion, 1 largo, -1 corto
double mas_alto = 0.0;
double mas_bajo = 0.0;

//+------------------------------------------------------------------+
int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Maximo/minimo de las `periodo` barras ANTERIORES a la barra 1.    |
//| El `.shift(1)` del fuente: la barra que decide no entra en su     |
//| propio canal.                                                     |
//+------------------------------------------------------------------+
bool CanalPrevio(const int periodo, double &alto, double &bajo)
  {
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, 2, periodo, h) != periodo) return(false);
   if(CopyLow(_Symbol, _Period, 2, periodo, l)  != periodo) return(false);
   alto = h[ArrayMaximum(h)];
   bajo = l[ArrayMinimum(l)];
   return(true);
  }

//+------------------------------------------------------------------+
//| ATR como media simple del True Range sobre la barra 1 y previas.  |
//+------------------------------------------------------------------+
bool AtrSimple(const int periodo, double &salida)
  {
   double h[], l[], c[];
   // Una barra extra: el TR de la primera necesita su cierre anterior.
   int n = periodo + 1;
   if(CopyHigh(_Symbol,  _Period, 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, 1, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, 1, n, c) != n) return(false);

   double suma = 0.0;
   // Los arrays vienen del mas viejo al mas nuevo; se saltea el indice 0,
   // que solo aporta su cierre como referencia del siguiente.
   for(int i = 1; i < n; i++)
     {
      double tr = MathMax(h[i] - l[i],
                          MathMax(MathAbs(h[i] - c[i - 1]),
                                  MathAbs(l[i] - c[i - 1])));
      suma += tr;
     }
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva())
      return;

   // La barra 1 es la ultima CERRADA: la que pudo generar la senal.
   double cierre = iClose(_Symbol, _Period, 1);
   double maximo = iHigh(_Symbol,  _Period, 1);
   double minimo = iLow(_Symbol,   _Period, 1);
   if(cierre == 0.0)
      return;

   double alto_ent, bajo_ent, alto_sal, bajo_sal, atr;
   bool hay_ent = CanalPrevio(InpChannelEntry, alto_ent, bajo_ent);
   bool hay_sal = CanalPrevio(InpChannelExit,  alto_sal, bajo_sal);
   bool hay_atr = AtrSimple(InpAtrPeriod, atr);

   bool entrada = false;
   bool salida  = false;

   // 1) Salidas, si hay posicion. Igual que el fuente: primero el canal,
   //    despues el trailing.
   if(posicion == 1)
     {
      bool cerrar = hay_sal && cierre < bajo_sal;
      if(!cerrar && hay_atr)
        {
         if(maximo > mas_alto) mas_alto = maximo;
         if(minimo <= mas_alto - InpAtrMult * atr) cerrar = true;
        }
      if(cerrar) { salida = true; posicion = 0; }
     }
   else
      if(posicion == -1)
        {
         bool cerrar = hay_sal && cierre > alto_sal;
         if(!cerrar && hay_atr)
           {
            if(minimo < mas_bajo) mas_bajo = minimo;
            if(maximo >= mas_bajo + InpAtrMult * atr) cerrar = true;
           }
         if(cerrar) { salida = true; posicion = 0; }
        }

   // 2) Entradas, solo si quedamos planos.
   if(posicion == 0 && hay_ent)
     {
      if(cierre > alto_ent)      { entrada = true; posicion =  1; mas_alto = maximo; }
      else if(cierre < bajo_ent) { entrada = true; posicion = -1; mas_bajo = minimo; }
     }

   // La maquina de estados corre siempre, para que su estado sea el mismo que
   // el del fuente; solo se OPERA dentro de la ventana declarada.
   if(!arnes.EnVentana())
      return;

   // Conflicto en la misma barra: vectorbt ignora las dos senales y mantiene
   // la posicion (decisions/0074).
   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
