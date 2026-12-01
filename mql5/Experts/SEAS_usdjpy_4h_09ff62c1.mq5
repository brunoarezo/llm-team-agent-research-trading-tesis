//+------------------------------------------------------------------+
//| SEAS_usdjpy_4h_09ff62c1.mq5                                      |
//| Patron de dia de la semana en el yen: compra el arranque de      |
//| semana tras una semana previa debil.                             |
//|                                                                  |
//| EL RETORNO DE LA SEMANA PREVIA VA DE SU PRIMER CIERRE AL ULTIMO  |
//|   No es cierre-de-semana contra cierre-de-semana como en         |
//|   `CALE_sp500_4h_8b0dda04`: aqui es                              |
//|   `(ultimo_prev - primero_prev) / primero_prev`, dentro de la    |
//|   MISMA semana. Dos estrategias de calendario que llaman igual a |
//|   cosas distintas.                                               |
//|                                                                  |
//|   El "primer cierre de la semana previa" se obtiene guardando el |
//|   primero de la semana en curso ANTES de sobrescribirlo al       |
//|   cambiar de semana.                                             |
//|                                                                  |
//| EL UMBRAL SE MIDE EN ATR RELATIVO                                |
//|   `(-retorno) > ret_min * (atr / cierre_anterior)`, con el ATR   |
//|   relativo tomado en la barra de arranque de semana. El signo    |
//|   esta invertido: exige que la semana previa haya CAIDO al menos |
//|   ret_min veces el ATR relativo.                                 |
//|                                                                  |
//| LA SEMANA ES LA ISO, y agrupar por lunes da los mismos grupos.   |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: pasa UNA vez. El motor no    |
//| abre ni cierra ahi.                                              |
//|                                                                  |
//| LA BARRA QUE SALE NO ENTRA: el fuente hace `continue`.           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpAtrN     = 21;                 // atr_n
input double   InpRetMin   = 0.47418776231787174; // ret_min
input int      InpHoldBars = 24;                 // hold_bars
input double   InpTpMult   = 2.739982913234868;  // tp_mult
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

datetime g_semana = 0;
bool     g_hay_semana = false;
double   g_primero = 0.0;        // primer cierre de la semana en curso
double   g_primero_prev = 0.0;   // primer cierre de la semana anterior
double   g_ultimo_prev = 0.0;    // ultimo cierre de la semana anterior
double   g_atr_pct = 0.0;
bool     g_hay_atr_pct = false;

bool   dentro = false;
int    barras = 0;
double p_ent = 0.0, a_ent = 0.0;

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
   double previo = iClose(_Symbol, _Period, 2);
   if(cierre <= 0.0)
      return;

   datetime lunes = LunesDe(iTime(_Symbol, _Period, 1));
   bool nueva = (!g_hay_semana) || (lunes != g_semana);

   double atr = 0.0;
   bool hay_atr = AtrSimple(1, InpAtrN, atr);

   if(nueva)
     {
      //--- El primero vigente pasa a ser el de la semana anterior ANTES de
      //--- sobrescribirlo. Ver la cabecera.
      g_primero_prev = g_primero;
      g_ultimo_prev = previo;
      g_primero = cierre;
      g_semana = lunes; g_hay_semana = true;
      g_hay_atr_pct = hay_atr && previo > 0.0;
      if(g_hay_atr_pct)
         g_atr_pct = atr / previo;
     }

   bool entrada = false;
   if(nueva && g_primero_prev > 0.0 && g_ultimo_prev > 0.0 && g_hay_atr_pct)
     {
      double ret = (g_ultimo_prev - g_primero_prev) / g_primero_prev;
      if((-ret) > InpRetMin * g_atr_pct)
         entrada = true;
     }

   bool salida = false;
   if(dentro)
     {
      barras++;
      double objetivo = p_ent + InpTpMult * a_ent;
      if(cierre > objetivo || barras >= InpHoldBars)
        {
         salida = true; dentro = false; barras = 0;
         //--- `continue` del fuente: esta barra ya no entra.
         if(arnes.Abierto())
            arnes.Cerrar();
         return;
        }
     }

   if(!dentro && entrada && hay_atr)
     { dentro = true; barras = 0; p_ent = cierre; a_ent = atr; }

   //--- Conflicto: el motor ignora las dos senales.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
