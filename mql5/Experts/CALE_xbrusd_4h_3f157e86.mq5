//+------------------------------------------------------------------+
//| CALE_xbrusd_4h_3f157e86.mq5                                      |
//| Patron de dia de semana en xbrusd 4h: compra en la primera mitad |
//| de la semana si la sesion anterior cerro debil frente a la       |
//| sesion previa a ella y el precio sigue sobre su media larga;     |
//| suelta por soporte de stop_n barras, por hold_bars o el viernes. |
//|                                                                  |
//| "SESION" ES DIA NATURAL, Y SE BUSCA SU FRONTERA RETROCEDIENDO     |
//|   prev_session_close es el ULTIMO cierre del dia natural          |
//|   ANTERIOR al de la barra que decide (disponible ya al abrir el  |
//|   nuevo dia); prev_prev_session_close es el del dia anterior a    |
//|   ese. El port busca, retrocediendo desde `desp`, el primer      |
//|   cambio de dia (ese cierre es el ultimo del dia anterior) y      |
//|   luego el siguiente cambio de dia para el segundo.               |
//|                                                                  |
//| ma_filtro Y weekday SON DE LA PROPIA BARRA (SIN DESPLAZAR);       |
//| support VA CON shift(1)                                          |
//|   ma = close.rolling(ma_filtro).mean() termina en desp. support =|
//|   low.shift(1).rolling(stop_n).min() termina en desp+1: nunca     |
//|   incluye el minimo de la barra que decide.                       |
//|                                                                  |
//| EL SOPORTE SE CONGELA EN LA ENTRADA                               |
//|   support_at_entry = support_level[entry_idx]: el stop de las     |
//|   barras siguientes compara contra ESE valor, no contra el       |
//|   soporte recalculado en cada barra.                              |
//|                                                                  |
//| LA SALIDA DEL VIERNES ES ADICIONAL AL STOP Y AL PLAZO             |
//|   weekday_vals[i] == 4 (viernes, convencion pandas) fuerza la     |
//|   salida sin importar el soporte ni bars_held.                    |
//|                                                                  |
//| NO HACE FALTA Calentar(): el estado es el de una operacion        |
//| abierta (soporte congelado, barras desde la entrada); la busqueda |
//| de fronteras de sesion y la media/soporte se recalculan con       |
//| CopyXxx en cada barra, sin buffer propio que llenar "al pasar".   |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDiaUmbral  = 2;                       // dia_umbral
input double   InpUmbralRet  = -0.006044122965132589;   // umbral_ret
input int      InpMaFiltro   = 43;                      // ma_filtro
input int      InpHoldBars   = 17;                      // hold_bars
input int      InpStopN      = 6;                       // stop_n
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define PY_VIERNES 4
#define TOPE_DIA   400
#define SIN_SOPORTE DBL_MAX   // centinela: no habia soporte valido al entrar

CTesisArnes arnes;

bool   g_en_pos        = false;
double g_support_entry = 0.0;
int    g_barras        = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int WeekdayPy(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(-1);
   MqlDateTime st; TimeToStruct(t, st);
   return((st.day_of_week + 6) % 7);
  }

long DiaNatural(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(-1);
   return((long)t / 86400);
  }

bool MediaCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

bool MinBajosEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

//--- Ultimo cierre del dia natural anterior al dia de `desp`, buscando
//--- hacia atras; devuelve tambien el desplazamiento donde se encontro
//--- (primera barra del dia anterior), para poder seguir buscando el
//--- dia previo a ese desde ahi.
bool UltimoCierreDiaAnterior(const int desp, double &salida, int &desp_hallado)
  {
   long diaHoy = DiaNatural(desp);
   if(diaHoy < 0) return(false);
   for(int j = desp + 1; j <= desp + TOPE_DIA; j++)
     {
      long dj = DiaNatural(j);
      if(dj < 0) return(false);
      if(dj != diaHoy)
        {
         double c = iClose(_Symbol, _Period, j);
         if(c <= 0.0) return(false);
         salida = c;
         desp_hallado = j;
         return(true);
        }
     }
   return(false);
  }

//--- Cierres de las dos sesiones (dias naturales) anteriores a `desp`.
bool SesionesPrevias(const int desp, double &prevClose, double &prevPrevClose)
  {
   int j1 = -1, j2 = -1;
   if(!UltimoCierreDiaAnterior(desp, prevClose, j1)) return(false);
   if(!UltimoCierreDiaAnterior(j1, prevPrevClose, j2)) return(false);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0) return;

   bool entrada = false, salida = false;
   int weekday = WeekdayPy(1);

   if(!g_en_pos)
     {
      if(weekday >= 0 && weekday <= InpDiaUmbral)
        {
         double prevClose = 0.0, prevPrevClose = 0.0;
         if(SesionesPrevias(1, prevClose, prevPrevClose) && prevPrevClose != 0.0)
           {
            double prevRet = (prevClose - prevPrevClose) / prevPrevClose;
            double ma = 0.0;
            bool hayMa = MediaCierresEn(1, InpMaFiltro, ma);
            if(hayMa && (prevRet < InpUmbralRet) && (c1 > ma))
              {
               double support = 0.0;
               bool haySupport = MinBajosEn(2, InpStopN, support);
               entrada         = true;
               g_en_pos        = true;
               g_support_entry = haySupport ? support : SIN_SOPORTE;
               g_barras        = 0;
              }
           }
        }
     }
   else
     {
      g_barras++;
      bool stopHit  = (g_support_entry != SIN_SOPORTE) && (c1 < g_support_entry);
      bool timeExit = (g_barras >= InpHoldBars);
      bool fridayExit = (weekday == PY_VIERNES);
      if(stopHit || timeExit || fridayExit)
        {
         salida   = true;
         g_en_pos = false;
        }
     }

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
