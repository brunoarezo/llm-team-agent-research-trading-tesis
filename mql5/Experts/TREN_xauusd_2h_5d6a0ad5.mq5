//+------------------------------------------------------------------+
//| TREN_xauusd_2h_5d6a0ad5.mq5                                      |
//| Ruptura del canal de maximos del oro 2h filtrada por el ratio de |
//| eficiencia de Kaufman; salida por canal de minimos o por         |
//| eficiencia caida a la mitad del umbral.                          |
//|                                                                  |
//| EL RATIO DE EFICIENCIA NUNCA ES NaN: SE RELLENA CON 0            |
//|   `er.replace([inf,-inf], nan).fillna(0.0)`. Durante el          |
//|   calentamiento, y cuando el recorrido es cero, er vale 0.0 -    |
//|   no vacio-, asi que 0 < er_min/2 y la SALIDA se emite igual.    |
//|   Tratarlo como "sin dato" apagaria esas salidas.                |
//|                                                                  |
//| RECORRIDO = SUMA DE |close.diff()| DE er_n BARRAS                |
//|   La ventana termina en la barra que decide e incluye el salto   |
//|   desde la barra anterior, asi que necesita er_n+1 cierres. El   |
//|   desplazamiento neto usa el MISMO cierre de referencia.         |
//|                                                                  |
//| LOS DOS CANALES EXCLUYEN LA BARRA QUE DECIDE                     |
//|   `.rolling(n).max().shift(1)` sobre high y `.min().shift(1)`    |
//|   sobre low: las ventanas empiezan en la barra 2.                |
//|                                                                  |
//| LA ENTRADA ES `>=` Y LA SALIDA `<` SOBRE LA MITAD DEL UMBRAL     |
//|   `er >= er_min` para entrar, `er < er_min/2.0` para salir: hay  |
//|   una banda muerta entre las dos y los umbrales no son iguales.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpErN       = 8;                    // er_n
input int      InpDonchianN = 10;                   // donchian_n
input double   InpErMin     = 0.18850391220713442;  // er_min
input int      InpExitN     = 14;                   // exit_n
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltos(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desp, const int n, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//--- Ratio de eficiencia. Devuelve SIEMPRE un numero: 0.0 donde pandas
//--- habria dejado NaN o infinito. Ver la cabecera.
double RatioEficiencia(void)
  {
   int total = InpErN + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, 1, total, c) != total) return(0.0);

   //--- c[0] es la mas antigua (barra 1+er_n), c[total-1] la barra 1.
   double recorrido = 0.0;
   for(int k = 1; k < total; k++)
      recorrido += MathAbs(c[k] - c[k - 1]);

   if(recorrido == 0.0) return(0.0);
   double neto = MathAbs(c[total - 1] - c[0]);
   return(neto / recorrido);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double er = RatioEficiencia();

   double canal_alto = 0.0, canal_bajo = 0.0;
   bool hay_alto = MaxAltos(2, InpDonchianN, canal_alto);
   bool hay_bajo = MinBajos(2, InpExitN, canal_bajo);

   bool ruptura   = hay_alto && (c1 > canal_alto);
   bool eficiente = (er >= InpErMin);
   bool entrada   = ruptura && eficiente;

   bool quiebre     = hay_bajo && (c1 < canal_bajo);
   bool ineficiente = (er < InpErMin / 2.0);
   bool salida      = quiebre || ineficiente;

   //--- Conflicto: 0 barras. La guarda queda igual, por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
