//+------------------------------------------------------------------+
//| CALE_xtiusd_1h_05159459.mq5                                      |
//| Jueves en el crudo: compra si la semana viene en negativo, con   |
//| stop por ATR y salida el viernes.                                |
//|                                                                  |
//| LA SEMANA ES LA SEMANA ISO, Y ESO SE PUEDE CALCULAR              |
//|   El fuente agrupa por `isocalendar().week + year*100`. MQL5 no  |
//|   tiene calendario ISO, pero no hace falta: las semanas ISO      |
//|   EMPIEZAN EN LUNES, asi que agrupar por                         |
//|                                                                  |
//|       (dias_desde_1970 + 3) / 7                                  |
//|                                                                  |
//|   —el +3 porque el 1 de enero de 1970 fue jueves— produce        |
//|   exactamente los mismos grupos. Comprobado sobre las 51.217     |
//|   barras del crudo: la correspondencia es biyectiva en los dos   |
//|   sentidos, un grupo ISO por grupo lunes y viceversa. Sin esa    |
//|   comprobacion no se habria podido sustituir.                    |
//|                                                                  |
//| EL RETORNO SE MIDE CONTRA EL *OPEN* DE LA SEMANA                 |
//|   `week_open = open.groupby(semana).transform("first")`: es el   |
//|   OPEN de la primera barra de la semana, no su cierre.           |
//|                                                                  |
//| EL RETORNO SE CONGELA EL MIERCOLES                               |
//|   `ret.where(dow >= 2).ffill()`: se actualiza en miercoles,      |
//|   jueves y viernes, y en la barra del jueves que decide ya vale  |
//|   el de esa misma barra —no el del cierre del miercoles, pese a  |
//|   lo que dice el comentario del fuente—. Se replica la conducta  |
//|   ejecutada, no la documentada (decisions/0101).                 |
//|                                                                  |
//| `entries` SE DEVUELVE EN CRUDO                                   |
//|   La maquina de estados del fuente solo gobierna las salidas: no |
//|   toca la serie de entradas. Filtrarla por posicion costaba una  |
//|   entrada de 207 en la validacion.                               |
//|                                                                  |
//| LA BARRA DE ENTRADA NO PUEDE SALIR                               |
//|   El fuente hace `continue` tras abrir.                          |
//|                                                                  |
//| EL STOP SE COMPARA CON EL CIERRE, NO CON EL MINIMO               |
//|   `close[i] < stop_price`. Un stop intrabarra dispararia mucho   |
//|   antes y mas veces.                                             |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada = 13;                 // hora_entrada
input int      InpHoraSalida  = 12;                 // hora_salida
input double   InpStopAtr     = 1.715953038855596;  // stop_atr
input int      InpAtrN        = 19;                 // atr_n
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

CTesisArnes arnes;

bool   dentro       = false;
double stop         = 0.0;
long   semana_curso = -1;
double apertura_sem = 0.0;
double ret_congelado = 0.0;
bool   hay_ret      = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Indice de semana que empieza en lunes. Ver la cabecera.
long SemanaDe(const datetime t)
  {
   long dias = (long)t / 86400;
   return((dias + 3) / 7);
  }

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

   datetime hora_barra = iTime(_Symbol, _Period, 1);
   double cierre = iClose(_Symbol, _Period, 1);
   double apertura = iOpen(_Symbol, _Period, 1);
   if(cierre <= 0.0 || apertura <= 0.0)
      return;

   //--- Primera barra de la semana: se guarda su OPEN, no su cierre.
   long sem = SemanaDe(hora_barra);
   if(sem != semana_curso)
     { semana_curso = sem; apertura_sem = apertura; }

   MqlDateTime t;
   TimeToStruct(hora_barra, t);
   //--- `dow >= 2` en pandas (lunes=0) es miercoles EN ADELANTE, sabado y
   //--- domingo incluidos. En MqlDateTime el domingo es 0 y el sabado 6, asi
   //--- que el complemento —todo menos lunes y martes— es la traduccion
   //--- exacta. Escribir el rango [3,5] dejaria fuera el fin de semana, que en
   //--- el crudo si tiene barras de domingo.
   if(t.day_of_week != 1 && t.day_of_week != 2 && apertura_sem > 0.0)
     {
      ret_congelado = (cierre - apertura_sem) / apertura_sem;
      hay_ret = true;
     }

   double atr = 0.0;
   bool hay_atr = AtrSimple(1, InpAtrN, atr);

   //--- Entrada CRUDA, sin filtrar por posicion.
   bool entrada = (t.day_of_week == 4)            // jueves
                  && (t.hour == InpHoraEntrada)
                  && hay_ret && ret_congelado < 0.0
                  && hay_atr;

   bool salida = false;
   if(!dentro && entrada)
     {
      dentro = true;
      stop = cierre - InpStopAtr * atr;
      //--- `continue`: esta barra no puede salir.
      if(!arnes.Abierto())
         arnes.AbrirLargo();
      return;
     }

   if(dentro)
     {
      if(cierre < stop
         || (t.day_of_week == 5 && t.hour == InpHoraSalida))   // viernes
        { salida = true; dentro = false; stop = 0.0; }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();
   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
