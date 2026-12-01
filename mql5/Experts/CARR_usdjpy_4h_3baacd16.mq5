//+------------------------------------------------------------------+
//| CARR_usdjpy_4h_3baacd16.mq5                                      |
//| Carry acumulado en usdjpy: compra de la ruptura de tendencia con |
//| retroceso contenido, suelta por cruce de la media o por          |
//| retroceso excesivo desde el maximo posterior a la entrada.       |
//|                                                                  |
//| ENTRADA Y SALIDA-POR-MEDIA LLEVAN shift(1)                       |
//|   `entry_condition.shift(1)` y `(close<sma).shift(1)` se evaluan |
//|   con los datos de la barra ANTERIOR a la decidida (desp+1), no  |
//|   de la barra actual. El ATR de la salida por stop SI es el de   |
//|   la barra actual (`atr_vals[i]`, sin desplazar).                |
//|                                                                  |
//| EL MAXIMO POSTERIOR A LA ENTRADA INCLUYE LA BARRA ACTUAL         |
//|   Se actualiza con el high de la barra que se esta evaluando     |
//|   (incluida la de entrada), no con el de la barra previa.        |
//|                                                                  |
//| LAS ENTRADAS Y SALIDAS SALEN FILTRADAS POR ESTADO                |
//|   `entries`/`exits` se marcan dentro del bucle segun             |
//|   `in_position`, igual que el port (g_en_posicion).               |
//|                                                                  |
//| HOLD_MAX ES VARIABLE MUERTA EN EL FUENTE                         |
//|   `cond_c` queda sin usar (placeholder reemplazado por False);   |
//|   la salida real es solo por media o por stop_atr. No se porta.  |
//|                                                                  |
//| ESTADO PROPIO (posicion + maximo posterior): HACE FALTA          |
//| Calentar() sobre la historia desde InpDesde.                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaLen       = 35;                  // ma_len
input int      InpLookback    = 30;                  // lookback
input int      InpAtrLen      = 17;                  // atr_len
input double   InpPullbackAtr = 1.801590604957845;   // pullback_atr
input double   InpStopAtr     = 2.5232448393851308;  // stop_atr
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_posicion = false;
double g_entry_high_water = TESIS_VACIO;
bool   g_caliente = false;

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
bool AtrSimpleAt(const int desp, const int n, double &salida)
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

bool RollingHighAt(const int desp, const int n, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

//--- valid & close>sma & pullback<pullback_atr, en `desp` (SIN desplazar).
void EntryConditionAt(const int desp, bool &out)
  {
   out = false;
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return;
   double sma, atr, rh;
   if(!Media(desp, InpMaLen, sma)) return;
   if(!AtrSimpleAt(desp, InpAtrLen, atr)) return;
   if(!RollingHighAt(desp, InpLookback, rh)) return;
   if(atr <= 0.0) return;
   double pullback = (rh - c) / atr;
   out = (c > sma) && (pullback < InpPullbackAtr);
  }

//--- close<sma en `desp` (SIN desplazar).
void ExitMaAt(const int desp, bool &out)
  {
   out = false;
   double c = iClose(_Symbol, _Period, desp);
   double sma;
   if(c <= 0.0 || !Media(desp, InpMaLen, sma)) return;
   out = (c < sma);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   double h1 = iHigh(_Symbol, _Period, desp);
   if(c1 <= 0.0 || h1 <= 0.0) return(false);

   //--- shift(1): se evaluan con los datos de desp+1.
   bool entry_sig, exit_ma;
   EntryConditionAt(desp + 1, entry_sig);
   ExitMaAt(desp + 1, exit_ma);

   double atr_now;
   bool hay_atr_now = AtrSimpleAt(desp, InpAtrLen, atr_now);

   if(g_en_posicion)
     {
      if(EsVacio(g_entry_high_water) || h1 > g_entry_high_water)
         g_entry_high_water = h1;

      bool cond_a = exit_ma;
      bool cond_b = false;
      if(hay_atr_now && atr_now > 0.0 && !EsVacio(g_entry_high_water))
        {
         double drawdown = (g_entry_high_water - c1) / atr_now;
         cond_b = drawdown > InpStopAtr;
        }

      if(cond_a || cond_b)
        {
         salida = true;
         g_en_posicion = false;
         g_entry_high_water = TESIS_VACIO;
        }
     }
   else
     {
      if(entry_sig)
        {
         entrada = true;
         g_en_posicion = true;
         g_entry_high_water = h1;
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
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("CARR_3baacd16: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
         g_en_posicion, ")");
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
   if(!Procesar(1, entrada, salida))
      return;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
