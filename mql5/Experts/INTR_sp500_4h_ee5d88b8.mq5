//+------------------------------------------------------------------+
//| INTR_sp500_4h_ee5d88b8.mq5                                       |
//| Port de "Compra del cierre debil del viernes en sp500 con salida |
//| el martes (prima de riesgo de fin de semana)".                    |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| `friday_open` NO ES LA APERTURA                                   |
//|   `close.groupby(date).transform("first")` es el primer CIERRE   |
//|   del dia, no su apertura. El retorno acumulado del viernes se   |
//|   mide contra esa referencia. Usar iOpen daria otra serie.        |
//|                                                                  |
//| LA VOLATILIDAD ES DIARIA Y LLEGA REZAGADA UN DIA                  |
//|   `close.resample("D").last()` -> retornos diarios -> desviacion |
//|   muestral de 16 -> `.shift(1)` -> `ffill` sobre el indice       |
//|   intradia. En la barra de hoy, la volatilidad que se usa cubre  |
//|   los 16 retornos que terminan AYER.                              |
//|                                                                  |
//|   En MQL5 no hay remuestreo, asi que se camina hacia atras       |
//|   recogiendo el ultimo cierre de cada dia: yendo hacia atras, la |
//|   primera barra que se encuentra de un dia mas viejo ES su       |
//|   ultima barra cronologica. Hacen falta 17 cierres diarios para  |
//|   los 16 retornos.                                                |
//|                                                                  |
//| SOLO LA PRIMERA RUPTURA DE CADA VIERNES ENTRA                     |
//|   `conteo_dia == 1`. Sin el deduplicado, cada barra del viernes  |
//|   por debajo del umbral seria una entrada.                        |
//|                                                                  |
//| LA MASCARA DE SALIDA SE QUEDA ENCENDIDA                           |
//|   `entry_group` corre desde cada entrada hasta la SIGUIENTE, no  |
//|   hasta la salida, asi que `bars_since_entry` sigue creciendo y  |
//|   la condicion de tiempo permanece cierta. Medido: 167 entradas  |
//|   y 10.785 salidas. El motor solo actua en la primera de cada    |
//|   tramo, pero la mascara es la que es y se replica.               |
//|                                                                  |
//|   En la barra de entrada `bars_since_entry` vale 0, asi que la   |
//|   salida es falsa: entrada y salida nunca coinciden.              |
//|                                                                  |
//| EL OBJETIVO SE MIDE CON LA VOLATILIDAD DE LA ENTRADA              |
//|   `k_tp * vol_at_entry`, congelada al entrar, no la de la barra  |
//|   en curso.                                                       |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNVol     = 16;                  // dias de la volatilidad (n_vol)
input double   InpKUmbral  = 0.517500986912508;   // umbral de caida, en vol (k_umbral)
input double   InpKTp      = 2.3483526144883613;  // objetivo, en vol (k_tp)
input int      InpHoldBars = 11;                  // plazo en barras (hold_bars)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

// 17 dias de ~6 barras mas la jornada en curso; sobra margen para festivos.
#define MAX_RETROCESO 500

CTesisArnes arnes;

// Grupo abierto por la ultima entrada. NO se cierra al salir: dura hasta la
// entrada siguiente, que es como el fuente construye `entry_group`.
long   contador_barras = 0;
long   barra_entrada   = -1;
double precio_entrada  = 0.0;
double vol_entrada     = 0.0;
datetime dia_ultima_entrada = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime DiaDe(const datetime t) { return(t - (t % 86400)); }

//+------------------------------------------------------------------+
//| Primer cierre del dia de la barra 1.                             |
//+------------------------------------------------------------------+
bool PrimerCierreDelDia(const datetime dia_hoy, double &salida)
  {
   double primero = iClose(_Symbol, _Period, 1);
   if(primero == 0.0) return(false);

   for(int s = 2; s < MAX_RETROCESO; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0) break;
      if(DiaDe(t) != dia_hoy) break;
      double c = iClose(_Symbol, _Period, s);
      if(c == 0.0) break;
      primero = c;                    // la ultima que se ve es la primera del dia
     }
   salida = primero;
   return(true);
  }

//+------------------------------------------------------------------+
//| Desviacion muestral (ddof=1) de los 16 retornos diarios que      |
//| terminan AYER.                                                    |
//+------------------------------------------------------------------+
bool VolatilidadDiariaRezagada(const datetime dia_hoy, double &salida)
  {
   int necesarios = InpNVol + 1;      // 17 cierres -> 16 retornos
   double cierres[];
   ArrayResize(cierres, necesarios);
   int n = 0;
   datetime ultimo_dia = dia_hoy;

   for(int s = 1; s < MAX_RETROCESO && n < necesarios; s++)
     {
      datetime t = iTime(_Symbol, _Period, s);
      if(t == 0) break;
      datetime d = DiaDe(t);
      if(d != ultimo_dia)
        {
         double c = iClose(_Symbol, _Period, s);
         if(c == 0.0) break;
         cierres[n] = c;              // ultima barra cronologica de ese dia
         n++;
         ultimo_dia = d;
        }
     }
   if(n < necesarios) return(false);

   // cierres[0] es el dia mas reciente ya cerrado.
   double ret[];
   ArrayResize(ret, InpNVol);
   for(int j = 0; j < InpNVol; j++)
     {
      if(cierres[j + 1] == 0.0) return(false);
      ret[j] = cierres[j] / cierres[j + 1] - 1.0;
     }

   double m = 0.0;
   for(int j = 0; j < InpNVol; j++) m += ret[j];
   m /= InpNVol;

   double s2 = 0.0;
   for(int j = 0; j < InpNVol; j++)
     {
      double d = ret[j] - m;
      s2 += d * d;
     }
   salida = MathSqrt(s2 / (InpNVol - 1));   // ddof=1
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

   contador_barras++;

   MqlDateTime d;
   TimeToStruct(t, d);
   int dow = (d.day_of_week + 6) % 7;      // pandas: 0 = lunes
   datetime dia_hoy = DiaDe(t);

   double vol;
   bool hay_vol = VolatilidadDiariaRezagada(dia_hoy, vol) && vol > 0.0;

   // --- entrada: primera ruptura del viernes -------------------------------
   bool entrada = false;
   if(dow == 4 && hay_vol && dia_ultima_entrada != dia_hoy)
     {
      double primero;
      if(PrimerCierreDelDia(dia_hoy, primero) && primero != 0.0)
        {
         double cum = (cierre - primero) / primero;
         if(cum < -InpKUmbral * vol)
           {
            entrada = true;
            dia_ultima_entrada = dia_hoy;
            barra_entrada  = contador_barras;
            precio_entrada = cierre;
            vol_entrada    = vol;
           }
        }
     }

   // --- salida: solo si NO hay entrada en esta barra ------------------------
   bool salida = false;
   if(!entrada && barra_entrada >= 0)
     {
      long barras = contador_barras - barra_entrada;
      if(barras > 0)
        {
         bool por_tiempo = barras >= InpHoldBars;
         bool por_objetivo = vol_entrada > 0.0
                             && (cierre - precio_entrada) / precio_entrada
                                >= InpKTp * vol_entrada;
         salida = por_tiempo || por_objetivo;
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
