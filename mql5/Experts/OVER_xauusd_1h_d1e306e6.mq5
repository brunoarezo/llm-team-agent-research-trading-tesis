//+------------------------------------------------------------------+
//| OVER_xauusd_1h_d1e306e6.mq5                                      |
//| Sobrenoche del oro con freno tras un tramo bajista y stop por    |
//| ATR fijado al entrar.                                            |
//|                                                                  |
//| EL RETORNO DEL TRAMO EXCLUYE LA BARRA QUE DECIDE                 |
//|   `close.shift(1) / close.shift(1 + ventana) - 1`. Los dos       |
//|   extremos estan desplazados una barra: el numerador es el       |
//|   cierre ANTERIOR y el denominador el de `ventana + 1` atras.    |
//|                                                                  |
//|   Escribirlo desde la barra actual —el error natural— mueve la   |
//|   ventana entera un paso y cambia el filtro justo en las barras  |
//|   que rozan el umbral, que son las que deciden.                  |
//|                                                                  |
//| EL FILTRO ES UN SUELO, NO UN TECHO                               |
//|   `ret_tramo >= -umbral_ret`: entra mientras el tramo NO haya    |
//|   caido mas de un 0,89%. Es un freno ante caidas, no una         |
//|   exigencia de subida — con `<=` la estrategia haria justo lo    |
//|   contrario y seguiria pareciendo razonable.                     |
//|                                                                  |
//| EL ATR SE CONGELA EN LA ENTRADA                                  |
//|   El stop usa el ATR de la barra en que se abrio, no el vigente. |
//|   Recalcularlo cada barra moveria el stop con la posicion ya     |
//|   abierta.                                                       |
//|                                                                  |
//| LA BARRA QUE SALE NO ENTRA: el fuente hace `continue`.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada = 22;                   // hora_entrada
input int      InpVentanaDia  = 8;                    // ventana_dia
input double   InpUmbralRet   = 0.008854747566182139; // umbral_ret
input int      InpHoldBars    = 12;                   // hold_bars
input double   InpStopAtr     = 2.4819261031703985;   // stop_atr
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

bool   dentro  = false;
int    barras  = 0;
double p_ent   = 0.0;
double atr_ent = 0.0;
bool   hay_atr = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en la barra `desp`.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   //--- Los DOS extremos desplazados una barra. Ver la cabecera.
   double c_prev  = iClose(_Symbol, _Period, 2);
   double c_atras = iClose(_Symbol, _Period, 2 + InpVentanaDia);
   bool condicion = false;
   if(t.hour == InpHoraEntrada && c_prev > 0.0 && c_atras > 0.0)
      condicion = (c_prev / c_atras - 1.0 >= -InpUmbralRet);

   bool entrada = false, salida = false;

   if(dentro)
     {
      barras++;
      bool stop = hay_atr && (cierre <= p_ent - InpStopAtr * atr_ent);
      if(barras >= InpHoldBars || stop)
        {
         salida = true; dentro = false; barras = 0;
         hay_atr = false;
         //--- `continue` del fuente: esta barra ya no entra.
         if(arnes.Abierto())
            arnes.Cerrar();
         return;
        }
     }

   if(!dentro && condicion)
     {
      double atr = 0.0;
      hay_atr = AtrSimple(1, InpVentanaDia, atr);
      entrada = true; dentro = true; barras = 0;
      p_ent = cierre; atr_ent = atr;
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
