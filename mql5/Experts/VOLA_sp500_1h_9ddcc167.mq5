//+------------------------------------------------------------------+
//| VOLA_sp500_1h_9ddcc167.mq5                                       |
//| Port de "Venta de la prima de volatilidad realizada en el S&P    |
//| por fade de la apertura en hueco de la sesion de contado".        |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA SALIDA NO CUELGA DE LA POSICION, CUELGA DE CADA ENTRADA CRUDA  |
//|   El fuente recorre TODAS las barras de entrada, tambien las que  |
//|   el motor ignora por haber ya posicion, y a cada una le pone su  |
//|   salida en la mascara. Una entrada descartada puede por tanto    |
//|   cerrar la posicion de otra. Colgar la salida de un estado       |
//|   "estoy dentro" da otra estrategia, asi que aqui se reconstruye  |
//|   igual: en cada barra se mira si es la salida de alguna entrada  |
//|   cruda de las ultimas max_hold barras.                           |
//|                                                                  |
//| LA BARRA DE APERTURA ES LA DE LAS 14 EN DATOS HORARIOS            |
//|   (hour==13 & minute>=30) nunca se cumple con barras de una hora, |
//|   porque el minuto siempre es 0: manda el segundo termino,        |
//|   (hour==14 & minute==0).                                         |
//|                                                                  |
//| EL NIVEL DE REFERENCIA ES DEL DIA, NO DE LA VISPERA               |
//|   groupby(day).ffill() no cruza la medianoche: si el dia todavia  |
//|   no tiene ninguna barra previa a la apertura, el nivel es NaN y  |
//|   no hay senal.                                                   |
//|                                                                  |
//| EL CAMBIO DE DIA CIERRA EN LA BARRA ANTERIOR                      |
//|   exit_pos = j - 1: la salida se atribuye a la barra de ANTES de  |
//|   la que cambia de dia. Se puede saber a tiempo porque la barra   |
//|   que cambia de dia ya esta abierta cuando se decide.             |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpAtrPeriod    = 10;                    // ventana del ATR
input double   InpGapThreshold = 0.39317520961979274;   // hueco minimo en ATR
input int      InpMaxHoldBars  = 9;                     // tope de barras en posicion
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

#define HORA_APERTURA      14
#define HORA_PREAPERTURA   13   // ultima hora que cuenta como previa
#define HORA_CIERRE_SESION 19

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int HoraDe(const int desplaz)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desplaz), st);
   return(st.hour);
  }

// Identificador de dia natural, para comparar sin depender del formato.
long DiaDe(const int desplaz)
  {
   datetime t = iTime(_Symbol, _Period, desplaz);
   return((long)(t / 86400));
  }

//+------------------------------------------------------------------+
//| Ultimo cierre previo a la apertura DENTRO del mismo dia natural.  |
//+------------------------------------------------------------------+
bool NivelPreapertura(const int desplaz, double &salida)
  {
   long dia = DiaDe(desplaz);
   for(int k = desplaz; k < desplaz + 48; k++)
     {
      if(iTime(_Symbol, _Period, k) == 0) return(false);
      if(DiaDe(k) != dia) return(false);          // el groupby no cruza el dia
      if(HoraDe(k) <= HORA_PREAPERTURA)
        {
         salida = iClose(_Symbol, _Period, k);
         return(salida != 0.0);
        }
     }
   return(false);
  }

bool AtrSimple(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);
   double suma = 0.0;
   for(int i = 1; i < n; i++)
      suma += MathMax(h[i] - l[i],
                      MathMax(MathAbs(h[i] - c[i-1]), MathAbs(l[i] - c[i-1])));
   salida = suma / periodo;
   return(salida != 0.0);   // atr.replace(0, NaN) del fuente
  }

//+------------------------------------------------------------------+
//| ¿La barra `desplaz` dispara la entrada cruda?                     |
//+------------------------------------------------------------------+
bool EsEntradaCruda(const int desplaz)
  {
   if(HoraDe(desplaz) != HORA_APERTURA) return(false);
   double nivel, atr;
   if(!NivelPreapertura(desplaz, nivel)) return(false);
   if(!AtrSimple(desplaz, InpAtrPeriod, atr)) return(false);
   double cierre = iClose(_Symbol, _Period, desplaz);
   if(cierre == 0.0) return(false);
   double hueco = (cierre - nivel) / atr;
   return(hueco < 0.0 && MathAbs(hueco) > InpGapThreshold);
  }

//+------------------------------------------------------------------+
//| Desplazamiento de la barra de salida que le corresponde a la      |
//| entrada cruda situada en `d`, o -1 si todavia no esta decidida.   |
//|                                                                  |
//| Los indices crecientes de pandas son desplazamientos decrecientes |
//| aqui: su `j - 1` es nuestro `j + 1`.                              |
//+------------------------------------------------------------------+
int SalidaDe(const int d)
  {
   double objetivo;
   if(!NivelPreapertura(d, objetivo)) return(-1);
   long dia_entrada = DiaDe(d);
   int  limite = d - InpMaxHoldBars;

   for(int j = d - 1; j >= 0 && j >= limite; j--)
     {
      if(DiaDe(j) != dia_entrada)
        {
         // Se sale de la sesion: cierra en la barra anterior, y si esa es
         // la propia entrada, en la siguiente a la entrada.
         int e = (j + 1 < d) ? j + 1 : d - 1;
         return(e);
        }
      if(j == 0)
         return(-1);          // la barra viva aun no tiene cierre: sin decidir
      if(iClose(_Symbol, _Period, j) >= objetivo) return(j);
      if(HoraDe(j) == HORA_CIERRE_SESION)         return(j);
     }
   return(limite >= 1 ? limite : -1);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   bool entrada = EsEntradaCruda(1);

   // ¿Alguna entrada cruda de las ultimas max_hold barras cierra aqui?
   bool salida = false;
   for(int d = 2; d <= InpMaxHoldBars + 1 && !salida; d++)
     {
      if(iTime(_Symbol, _Period, d) == 0) break;
      if(EsEntradaCruda(d) && SalidaDe(d) == 1)
         salida = true;
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
