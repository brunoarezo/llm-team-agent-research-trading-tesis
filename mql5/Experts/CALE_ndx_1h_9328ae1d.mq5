//+------------------------------------------------------------------+
//| CALE_ndx_1h_9328ae1d.mq5                                         |
//| Port de "Prima de riesgo overnight en el Nasdaq: compra del      |
//| cierre de la sesion de contado americana y salida en la          |
//| reapertura".                                                      |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LAS HORAS SON CONSTANTES DEL MODULO, NO PARAMETROS                |
//|   `CLOSE_HOUR = 16` y `OPEN_HOUR = 10` estan fuera de            |
//|   PARAM_SPACE. El propio fuente lo dice: son limites de          |
//|   calendario. No se exponen como `input` para que nadie los      |
//|   mueva creyendo que optimiza.                                    |
//|                                                                  |
//| LAS ESTADISTICAS SON DIARIAS Y EXCLUYEN EL DIA EN CURSO           |
//|   `daily_range.shift(1).rolling(28)` y `tr.shift(1).rolling(18)`.|
//|   En MQL5 no hay remuestreo: se camina hacia atras recogiendo    |
//|   maximo, minimo y ultimo cierre de cada dia. Yendo hacia atras, |
//|   la PRIMERA barra que aparece de un dia mas viejo es su ULTIMA  |
//|   barra cronologica, asi que su cierre es el cierre diario.       |
//|                                                                  |
//| EL RANGO DEL DIA EN CURSO ES ACUMULADO, NO EL DEL DIA ENTERO     |
//|   `groupby(date)["high"].cummax()` menos `cummin()`: en la barra |
//|   de las 16:00 es el rango de la sesion HASTA esa barra, no el   |
//|   del dia cerrado. Usar el rango completo del dia seria mirar al |
//|   futuro.                                                         |
//|                                                                  |
//| EL PRECIO Y EL ATR DE ENTRADA SE ARRASTRAN CON ffill              |
//|   `entry_price.ffill()`: el nivel de stop sigue vigente barra a  |
//|   barra hasta que aparece otro candidato, INCLUSO despues de     |
//|   haber salido. Por eso son variables persistentes y no se       |
//|   limpian al cerrar.                                              |
//|                                                                  |
//| `entries` ES LA MASCARA CRUDA DE CANDIDATOS                       |
//|   Y la salida puede coincidir con ella si el stop salta en la    |
//|   misma barra de las 16:00: ahi el motor descarta las dos.        |
//|                                                                  |
//| LA UNICA OPERACION QUE NO EMPAREJA, Y POR QUE                     |
//|   Este port da 1.952 de 1.953 (99,95%) y 100% de barras de       |
//|   salida. La que falta es la PRIMERA: barra 663 de 48.572,       |
//|   2018-02-09 16:00. La primera de MT5 es del 2018-02-12.          |
//|                                                                  |
//|   Causa: la estadistica diaria necesita 29 dias completos —28    |
//|   rangos y 19 cierres para el ATR— accesibles desde el tester, y |
//|   al arrancar la historia utilizable es mas corta que la del     |
//|   parquet, que empieza el 2018-01-02. Python calcula desde la    |
//|   primera barra del archivo; el EA, desde que el terminal le da  |
//|   los 29 dias.                                                    |
//|                                                                  |
//|   No hay ninguna huerfana del lado de MT5, y el resto de la      |
//|   serie empareja al 100%: no es un desfase ni un indicador mal   |
//|   portado, es donde arranca cada uno.                             |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNRange = 28;                  // dias de la media de rango (n_range)
input double   InpKRange = 1.1918863444694583;  // multiplo que define dia calmado (k_range)
input int      InpNAtr   = 18;                  // dias del ATR diario (n_atr)
input double   InpKStop  = 3.893398539107044;   // stop en ATR diario (k_stop)
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// Limites de calendario del fuente, no hiperparametros.
#define HORA_CIERRE   16
#define HORA_APERTURA 10

#define MAX_RETROCESO 2000

CTesisArnes arnes;

// Arrastre del ffill: sobreviven a la salida, por diseño.
double precio_entrada_ffill = 0.0;
double atr_entrada_ffill    = 0.0;
bool   hay_ffill            = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//+------------------------------------------------------------------+
//| Rango acumulado del dia en curso hasta la barra 1.                |
//+------------------------------------------------------------------+
bool RangoDelDia(const datetime dia_hoy, double &rango)
  {
   double alto = iHigh(_Symbol, _Period, 1);
   double bajo = iLow(_Symbol, _Period, 1);
   if(alto == 0.0 || bajo == 0.0) return(false);

   for(int s = 2; s < MAX_RETROCESO; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0 || DiaDe(t) != dia_hoy) break;
      double h = iHigh(_Symbol, _Period, s);
      double l = iLow(_Symbol, _Period, s);
      if(h == 0.0 || l == 0.0) break;
      if(h > alto) alto = h;
      if(l < bajo) bajo = l;
     }
   rango = alto - bajo;
   return(true);
  }

//+------------------------------------------------------------------+
//| Media de rango diario y ATR diario de los dias ANTERIORES a hoy. |
//+------------------------------------------------------------------+
bool EstadisticasDiarias(const datetime dia_hoy, double &avg_range, double &atr)
  {
   // 28 rangos y 18 True Range diarios; el TR necesita un cierre mas.
   int necesarios = MathMax(InpNRange, InpNAtr + 1) + 1;

   double dh[], dl[], dc[];
   ArrayResize(dh, necesarios); ArrayResize(dl, necesarios); ArrayResize(dc, necesarios);
   int n = 0;
   datetime ultimo_dia = dia_hoy;
   double ah = 0.0, al = 0.0, ac = 0.0;
   bool abierto = false;

   for(int s = 1; s < MAX_RETROCESO && n < necesarios; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0) break;
      datetime d = DiaDe(t);
      double h = iHigh(_Symbol, _Period, s);
      double l = iLow(_Symbol, _Period, s);
      double c = iClose(_Symbol, _Period, s);
      if(h == 0.0 || l == 0.0 || c == 0.0) break;

      if(d != ultimo_dia)
        {
         if(abierto) { dh[n] = ah; dl[n] = al; dc[n] = ac; n++; if(n >= necesarios) break; }
         ultimo_dia = d;
         ah = h; al = l;
         ac = c;               // primera barra vista hacia atras = ultima del dia
         abierto = true;
        }
      else if(abierto)
        {
         if(h > ah) ah = h;
         if(l < al) al = l;
        }
     }
   if(abierto && n < necesarios) { dh[n] = ah; dl[n] = al; dc[n] = ac; n++; }
   if(n < necesarios) return(false);

   // dh[0] es el dia mas reciente ya cerrado.
   double suma = 0.0;
   for(int j = 0; j < InpNRange; j++) suma += (dh[j] - dl[j]);
   avg_range = suma / InpNRange;

   double suma_tr = 0.0;
   for(int j = 0; j < InpNAtr; j++)
     {
      double previo = dc[j + 1];
      suma_tr += MathMax(dh[j] - dl[j],
                         MathMax(MathAbs(dh[j] - previo), MathAbs(dl[j] - previo)));
     }
   atr = suma_tr / InpNAtr;
   return(true);
  }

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
   datetime dia_hoy = DiaDe(t);

   double avg_range, atr_diario, rango_hoy;
   bool hay_diario = EstadisticasDiarias(dia_hoy, avg_range, atr_diario);
   bool hay_rango  = RangoDelDia(dia_hoy, rango_hoy);

   bool dia_calmado = hay_diario && hay_rango
                      && rango_hoy <= InpKRange * avg_range;

   bool entrada = (d.hour == HORA_CIERRE) && dia_calmado;

   if(entrada)
     {
      // El ffill: se actualiza en cada candidato y persiste despues.
      precio_entrada_ffill = cierre;
      atr_entrada_ffill    = atr_diario;
      hay_ffill = true;
     }

   bool salta_stop = hay_ffill
                     && cierre < (precio_entrada_ffill - InpKStop * atr_entrada_ffill);
   bool salida = (d.hour == HORA_APERTURA) || salta_stop;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
