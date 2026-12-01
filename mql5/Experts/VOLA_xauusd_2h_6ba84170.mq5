//+------------------------------------------------------------------+
//| VOLA_xauusd_2h_6ba84170.mq5                                      |
//| Ruptura de volatilidad tras compresion en percentil en el oro:   |
//| compra la ruptura del canal cuando el rango medio reciente esta  |
//| en un percentil bajo de su propia historia y la vela de ruptura  |
//| tiene cuerpo. Salida por stop fijo (minimo previo a la entrada), |
//| por racha de cierres a la baja, o por plazo.                     |
//|                                                                  |
//| LAS ENTRADAS DEVUELTAS SON CRUDAS; LAS SALIDAS SALEN DE UN BUCLE  |
//| QUE SE AUTOALIMENTA CON ESAS MISMAS ENTRADAS CRUDAS                |
//|   El fuente calcula `entries` como condicion vectorizada (nunca   |
//|   se filtra por posicion) y la devuelve sin tocar. Un bucle       |
//|   APARTE usa esas mismas `entries` para decidir, el solo, cuando  |
//|   generar cada `exits`. Ese bucle NO tiene `continue` entre el    |
//|   bloque de salida y el de entrada: si una barra cierra una       |
//|   posicion y la misma barra cumple la condicion de entrada, el    |
//|   bucle reabre dentro de SU PROPIA contabilidad (nuevo stop,      |
//|   nueva racha) en la misma iteracion -- aunque esa barra sea un   |
//|   conflicto que el motor de ejecucion (y el arnes) van a ignorar  |
//|   por completo. Por eso este port lleva DOS estados separados:    |
//|   uno que replica fielmente la generacion de señales de Python    |
//|   (`gen_*`, para que `entries`/`exits` salgan identicos) y la      |
//|   ejecucion real contra el arnes, que sigue la guarda de          |
//|   conflicto estandar. Confirmado con el conteo del fuente: 6      |
//|   conflictos sobre 742 entradas/591 salidas crudas para 585       |
//|   operaciones.                                                    |
//|                                                                  |
//| EL PERCENTIL CUENTA MENORES O IGUALES, SOBRE EL RANGO MEDIO (NO    |
//| EL RANGO), SIN DESPLAZAR                                           |
//|   `comp_range_avg = (high-low).rolling(comp_len).mean()` incluye  |
//|   la barra que decide; `comp_rank` es su percentil (<=) dentro de |
//|   las ref_len barras que terminan en ella, sin desplazar tampoco. |
//|                                                                  |
//| EL CANAL DE RUPTURA Y EL STOP SI VAN DESPLAZADOS                  |
//|   `prior_high_max`/`prior_low_min` usan `shift(1).rolling(comp_len)`|
//|   y se leen desde la barra 2.                                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpCompLen    = 5;                     // comp_len
input int      InpRefLen     = 33;                     // ref_len
input double   InpCompPct    = 35.70652648410868;      // comp_pct
input int      InpExhaustBars = 3;                      // exhaust_bars
input int      InpHoldMax    = 5;                        // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

// Estado de GENERACION: replica el bucle del fuente, solo para que
// entries/exits salgan identicos. No es el estado real de la cuenta.
bool   gen_dentro       = false;
int    gen_barras       = 0;
bool   gen_stop_valido   = false;
double gen_stop          = 0.0;
int    gen_racha         = 0;
bool   gen_prev_valido   = false;
double gen_prev_close    = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de (high-low) de `n` barras terminando en `desp`.
bool MediaRango(const int desp, const int n, double &salida)
  {
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   if(CopyLow(_Symbol,  _Period, desp, n, l) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (h[k] - l[k]);
   salida = s / n;
   return(true);
  }

//--- Percentil (0..100, cuenta menores o iguales) de comp_range_avg en
//--- `desp` dentro de las InpRefLen barras que terminan en ella.
bool CompRank(const int desp, double &salida)
  {
   double actual;
   if(!MediaRango(desp, InpCompLen, actual)) return(false);

   int cuenta = 0;
   for(int k = 0; k < InpRefLen; k++)
     {
      double v;
      if(!MediaRango(desp + k, InpCompLen, v)) return(false);
      if(v <= actual) cuenta++;
     }
   salida = (double)cuenta / InpRefLen * 100.0;
   return(true);
  }

//--- Maximo/minimo de `n` altos/bajos terminando en `desp`.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double o1 = iOpen(_Symbol, _Period, 1);
   double h1 = iHigh(_Symbol, _Period, 1);
   double l1 = iLow(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double rank1 = 0.0, prior_high = 0.0, prior_low = 0.0;
   bool hay_rank  = CompRank(1, rank1);
   bool hay_phigh = MaxAltos(2, InpCompLen, prior_high);
   bool hay_plow  = MinBajos(2, InpCompLen, prior_low);

   bool is_compressed = hay_rank && (rank1 < InpCompPct);
   bool breaks_out     = hay_phigh && (c1 > prior_high);

   double bar_range = h1 - l1;
   double body_ratio = (bar_range != 0.0) ? ((c1 - o1) / bar_range) : 0.0;
   bool has_body = (c1 > o1) && (body_ratio > 0.5);

   bool entrada_cruda = is_compressed && breaks_out && has_body;

   //--- 1) Bloque de SALIDA del bucle de generacion, con el estado previo.
   bool salida_cruda = false;
   if(gen_dentro)
     {
      gen_barras++;

      bool cond_a = gen_stop_valido && (c1 < gen_stop);

      bool cond_b;
      if(gen_prev_valido && (c1 < gen_prev_close)) gen_racha++;
      else gen_racha = 0;
      cond_b = (gen_racha >= InpExhaustBars);

      bool cond_c = (gen_barras >= InpHoldMax);

      if(cond_a || cond_b || cond_c)
        {
         salida_cruda = true;
         gen_dentro = false;
         gen_barras = 0;
         gen_stop_valido = false;
         gen_racha = 0;
         gen_prev_valido = false;
        }
      else
        {
         gen_prev_close = c1;
         gen_prev_valido = true;
        }
     }

   //--- 2) Bloque de ENTRADA del bucle de generacion: SIN "continue" antes,
   //--- se evalua con el estado ya actualizado por el bloque de salida.
   if(!gen_dentro && entrada_cruda)
     {
      gen_dentro = true;
      gen_barras = 0;
      gen_stop_valido = hay_plow;
      gen_stop = prior_low;
      gen_racha = 0;
      gen_prev_close = c1;
      gen_prev_valido = true;
     }

   //--- 3) Ejecucion real: señales crudas, guarda de conflicto estandar.
   //--- Conflictos: 6 de 742 entradas / 591 salidas crudas.
   bool entrada = entrada_cruda;
   bool salida  = salida_cruda;

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
