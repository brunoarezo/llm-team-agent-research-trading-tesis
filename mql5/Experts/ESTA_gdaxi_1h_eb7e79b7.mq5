//+------------------------------------------------------------------+
//| ESTA_gdaxi_1h_eb7e79b7.mq5                                       |
//| Prima de mantener el indice aleman a traves del cierre europeo.  |
//|                                                                  |
//| ES LA MAS SIMPLE DE LAS 108, Y ESO ES LO QUE HAY QUE RESPETAR    |
//|   Dos horas y una media de 292 barras. No hay maquina de         |
//|   estados, ni stop, ni plazo: las entradas y las salidas son     |
//|   series crudas y el motor decide.                               |
//|                                                                  |
//|   La tentacion aqui es "mejorarla" anadiendo un plazo maximo,    |
//|   porque una salida que solo depende de la hora deja la posicion |
//|   abierta si esa hora falta un dia. No se hace: el trabajo del   |
//|   port es reproducir.                                            |
//|                                                                  |
//| LAS DOS HORAS SI SON PARAMETROS, a diferencia de casi todas las  |
//| demas de sobrenoche, donde estan fijas.                          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraCierreEu   = 17;   // hora_cierre_eu
input int      InpHoraAperturaEu = 9;    // hora_apertura_eu
input int      InpMaN            = 292;  // ma_n
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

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

//--- Lunes de la semana de `t`, como marca de tiempo. El 1 de enero de 1970
//--- fue jueves, de ahi el +3 para que la semana empiece en lunes.
datetime LunesDe(const datetime t)
  {
   long dias = (long)t / 86400;
   long semana = (dias + 3) / 7;
   return((datetime)((semana * 7 - 3) * 86400));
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

   double media = 0.0;
   bool hay = Media(1, InpMaN, media);

   bool entrada = (t.hour == InpHoraCierreEu) && hay && (cierre > media);
   bool salida  = (t.hour == InpHoraAperturaEu);

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
