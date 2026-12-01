//+------------------------------------------------------------------+
//| REVE_btcusd_30min_b3e3f9a7.mq5                                   |
//| Prima de financiacion del fin de semana en btcusd: compra la      |
//| sobreextension bajista (close muy por debajo de su SMA corta, en  |
//| unidades de ATR) durante viernes/sabado/domingo, con el regimen de |
//| mediano plazo todavia alcista. Sale al recuperar la SMA corta, por |
//| plazo o por stop de emergencia.                                   |
//|                                                                   |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 36 VECES SOBRE 303 OPS         |
//|   El fuente NO usa `continue` ni `if/else` entre el bloque de      |
//|   salida y el de entrada: son dos `if` separados. Si la salida      |
//|   cierra la posicion en esta misma iteracion, el segundo `if`       |
//|   (ya sin posicion) puede abrir una nueva en la MISMA barra. Esa   |
//|   maquina de estados interna SI permite el solapamiento; es        |
//|   `from_signals` (sin conflict_mode) el que despues anula las dos  |
//|   señales en esas 36 barras. El port replica el estado propio tal  |
//|   cual (entry_price, entry_sma_n, entry_atr, bars_in_trade) aunque  |
//|   quede desalineado de lo que el arnes ejecuto de verdad.          |
//|                                                                   |
//| LA ENTRADA USA LA CONDICION DE LA BARRA ANTERIOR, NO LA ACTUAL     |
//|   `entry_cond_vals[i-1]`: la condicion cruda (extension, regimen,  |
//|   fin de semana) se evalua un bar antes de abrir. entry_sma_n y    |
//|   entry_atr tambien se congelan con los valores de esa barra        |
//|   anterior (i-1); entry_price es el cierre de la barra de entrada  |
//|   (i), no el de i-1.                                               |
//|                                                                   |
//| low_liquidity ES VIERNES, SABADO O DOMINGO SEGUN LA PROPIA BARRA   |
//|   dayofweek de pandas (viernes=4) traducido directo al             |
//|   day_of_week de MQL5 (domingo=0): viernes=5, sabado=6, domingo=0. |
//|                                                                   |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE         |
//|   Calentar() repasa EvaluarBarra sobre [InpDesde, barra 1) para    |
//|   que entry_price/entry_sma_n/entry_atr/bars_in_trade lleguen       |
//|   formados, igual que el resto de la familia.                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNSma      = 33;                   // n_sma
input double   InpKExt      = 1.7779242357416423;   // k_ext
input int      InpMRegime   = 499;                  // m_regime
input int      InpHoldBars  = 29;                   // hold_bars
input double   InpStopK     = 4.4986308274829145;   // stop_k
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_pos        = false;
int    g_barras        = 0;
double g_entry_price   = 0.0;
double g_entry_sma_n   = 0.0;
double g_entry_atr     = 0.0;
bool   g_calentado     = false;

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

//--- ATR de media SIMPLE (14) terminando en `desp`.
bool Atr14(const int desp, double &salida)
  {
   int n = 14;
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

bool EsFinDeSemana(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   // pandas dayofweek: viernes=4, sabado=5, domingo=6.
   // MqlDateTime.day_of_week: domingo=0 ... sabado=6.
   return(st.day_of_week == 5 || st.day_of_week == 6 || st.day_of_week == 0);
  }

//--- Condicion cruda de entrada de la barra `desp`: valida, fin de
//--- semana, sobreextendida hacia abajo y regimen alcista.
bool CondicionEntrada(const int desp, double &sma_n_desp, double &atr_desp)
  {
   double cl = iClose(_Symbol, _Period, desp);
   if(cl <= 0.0) return(false);

   double sma_n = 0.0, sma_m = 0.0, atr = 0.0;
   if(!Media(desp, InpNSma, sma_n))    return(false);
   if(!Media(desp, InpMRegime, sma_m)) return(false);
   if(!Atr14(desp, atr))               return(false);
   if(atr <= 0.0)                      return(false);

   double ext = (cl - sma_n) / atr;
   bool overextended = (ext <= -InpKExt);
   bool regime_up    = (cl > sma_m);
   bool low_liq       = EsFinDeSemana(desp);

   sma_n_desp = sma_n;
   atr_desp   = atr;
   return(low_liq && overextended && regime_up);
  }

//--- Una barra del bucle del fuente: dos `if` SEPARADOS (sin continue
//--- ni else), asi que una salida puede dejar paso a una entrada en la
//--- misma barra. Ver la cabecera.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   if(g_en_pos)
     {
      g_barras++;
      double precio = iClose(_Symbol, _Period, desp);
      bool recovered      = (g_entry_sma_n > 0.0) && (precio >= g_entry_sma_n);
      bool time_stop       = (g_barras >= InpHoldBars);
      bool emergency_stop = (g_entry_atr > 0.0) && (precio <= g_entry_price - InpStopK * g_entry_atr);

      if(recovered || time_stop || emergency_stop)
        {
         salida   = true;
         g_en_pos = false;
         g_entry_price = 0.0;
         g_entry_sma_n = 0.0;
         g_entry_atr   = 0.0;
         g_barras      = 0;
        }
     }

   if(!g_en_pos)
     {
      datetime t_prev = iTime(_Symbol, _Period, desp + 1);
      if(t_prev != 0)
        {
         double sma_n_prev = 0.0, atr_prev = 0.0;
         if(CondicionEntrada(desp + 1, sma_n_prev, atr_prev))
           {
            double precio_actual = iClose(_Symbol, _Period, desp);
            if(precio_actual > 0.0)
              {
               entrada  = true;
               g_en_pos = true;
               g_entry_price = precio_actual;
               g_entry_sma_n = sma_n_prev;
               g_entry_atr   = atr_prev;
               g_barras      = 0;
              }
           }
        }
     }
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
      repasadas++;
     }
   Print("REVE_btcusd_b3e3f9a7: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_calentado)
     {
      Calentar();
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

   //--- Conflicto: 36 barras segun el .md. El motor ignora las dos; el
   //--- estado propio ya avanzo igual dentro de EvaluarBarra().
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
