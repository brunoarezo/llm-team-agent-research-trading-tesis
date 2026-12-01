//+------------------------------------------------------------------+
//| CALE_sp500_1h_e02030ae.mq5                                       |
//| Reposicion semanal en el S&P 1h: compra lunes o martes a la hora |
//| entry_hour si la sesion previa no subio mas de prev_cap por      |
//| ciento; suelta al tocar entry_price + tp_atr * ATR(14) por       |
//| cierre o a hold_bars barras.                                     |
//|                                                                  |
//| "LA SESION PREVIA" ES EL DIA NATURAL ANTERIOR CON DATOS          |
//|   daily_close = ultimo cierre de cada dia natural del indice;    |
//|   pct_change() y despues shift(1), ambos por POSICION en la      |
//|   serie diaria. En el dia d vale (c[d-1] / c[d-2] - 1) * 100,    |
//|   con d-1 y d-2 los dos dias anteriores QUE TIENEN BARRAS. El    |
//|   port recorre hacia atras desde la barra que decide: el primer  |
//|   cambio de dia da el ultimo cierre de d-1, el segundo el de d-2.|
//|   Sin estado: no hace falta repasar la historia para esto.       |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE (14), no Wilder.           |
//|   Se congela al entrar, junto con el cierre de la barra de        |
//|   entrada: el objetivo es entry_price + tp_atr * entry_atr.      |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 8 VECES                      |
//|   El bucle del fuente evalua la salida y despues, sin else, la   |
//|   entrada: si el plazo o el objetivo vencen un lunes o martes a  |
//|   las 12:00 con la condicion cumplida, marca las dos. El motor   |
//|   ignora las dos y SIGUE con la operacion vieja, mientras el     |
//|   bucle del fuente ya cuenta una nueva (nuevo precio, nuevo ATR, |
//|   plazo desde cero). El port lleva ese estado propio separado    |
//|   del arnes y aplica la guarda: la salida siguiente del fuente   |
//|   cierra la operacion vieja del motor, como en VectorBT.         |
//|                                                                  |
//| EL ESTADO SE CALIENTA: en_posicion bloquea entradas, asi que     |
//| Calentar() repasa la historia previa al arranque desplazado del  |
//| tester (acotada a InpDesde) sin operar.                          |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpEntryHour = 12;                    // entry_hour
input double   InpPrevCap   = 3.0722656177595633;    // prev_cap (por ciento)
input int      InpHoldBars  = 32;                    // hold_bars
input double   InpTpAtr     = 1.5585149479334546;    // tp_atr
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// Fija del fuente: atr14.
#define ATR_N 14
#define MAX_RETROCESO 200

CTesisArnes arnes;

bool   g_en_pos    = false;
int    g_barras    = 0;
double g_precio    = 0.0;
double g_atr       = 0.0;
bool   g_caliente  = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//--- ATR de media SIMPLE de `n` True Range terminando en `desp`.
bool AtrSimpleEn(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)            // orden ascendente: c[k-1] es la barra previa
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

//--- Retorno en por ciento de la sesion previa al dia de la barra `desp`.
bool RetornoSesionPrevia(const int desp, double &salida)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   datetime dia = DiaDe(t);
   double c1 = 0.0, c2 = 0.0;
   datetime d1 = 0;
   int encontrados = 0;
   for(int s = desp + 1; s < desp + MAX_RETROCESO; s++)
     {
      datetime ts = iTime(_Symbol, _Period, s);
      if(ts == 0) return(false);
      datetime ds = DiaDe(ts);
      if(encontrados == 0 && ds != dia)
        {
         c1 = iClose(_Symbol, _Period, s);    // ultima barra del dia d-1
         d1 = ds;
         encontrados = 1;
        }
      else if(encontrados == 1 && ds != d1)
        {
         c2 = iClose(_Symbol, _Period, s);    // ultima barra del dia d-2
         encontrados = 2;
         break;
        }
     }
   if(encontrados < 2 || c2 == 0.0) return(false);
   salida = (c1 / c2 - 1.0) * 100.0;
   return(true);
  }

//+------------------------------------------------------------------+
//| El bucle del fuente sobre la barra cerrada `desp`.               |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;
   datetime t = iTime(_Symbol, _Period, desp);
   double c = iClose(_Symbol, _Period, desp);
   if(t == 0 || c <= 0.0) return(false);

   if(g_en_pos)
     {
      g_barras++;                                   // bars_held = i - entry_idx
      bool objetivo = c >= g_precio + InpTpAtr * g_atr;
      if(objetivo || g_barras >= InpHoldBars)
        {
         salida = true;
         g_en_pos = false;
        }
     }

   //--- Sin else: el fuente puede volver a entrar en la barra en que sale.
   if(!g_en_pos)
     {
      MqlDateTime st;
      TimeToStruct(t, st);
      int dow = (st.day_of_week + 6) % 7;           // pandas: 0 = lunes
      if((dow == 0 || dow == 1) && st.hour == InpEntryHour)
        {
         double ret = 0.0, atr = 0.0;
         if(RetornoSesionPrevia(desp, ret) && ret < InpPrevCap
            && AtrSimpleEn(desp, ATR_N, atr))
           {
            entrada  = true;
            g_en_pos = true;
            g_barras = 0;
            g_precio = c;
            g_atr    = atr;
           }
        }
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CALE_e02030ae: calentamiento sobre ", repasadas, " barras previas (en posicion: ", g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   //--- Conflicto: 8 barras. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
