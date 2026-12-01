//+------------------------------------------------------------------+
//| MOME_ndx_4h_b2b55077.mq5                                         |
//| Momentum del Nasdaq en 4h por rango percentil del retorno        |
//| normalizado por volatilidad; sale al decaer el percentil, al     |
//| girar el signo o por plazo.                                      |
//|                                                                  |
//| LA PUNTUACION ES RETORNO SIMPLE SOBRE DESVIACION LOG             |
//|   `s = (close/close.shift(L) - 1) / (std(log_ret, L) * sqrt(L))` |
//|   con ddof=1 y min_periods=L: hacen falta L + 1 cierres. Un      |
//|   denominador nulo deja s en NaN.                                |
//|                                                                  |
//| EL PERCENTIL ES UN CONTEO `<=` DENTRO DE LA VENTANA, CONSIGO     |
//| MISMO INCLUIDO                                                    |
//|   `rolling(rank_window, min_periods=rank_window).apply(...)`:    |
//|   pandas solo llama a la funcion si las rank_window puntuaciones |
//|   son todas validas; el resultado es cuantos s_j <= s_actual     |
//|   dividido por rank_window, asi que nunca baja de 1/rank_window. |
//|   No es la interpolacion de `quantile`.                          |
//|                                                                  |
//|   Por barra se recalculan rank_window puntuaciones, cada una con |
//|   sus L retornos: rank_window + L cierres en total.              |
//|                                                                  |
//| if/else: la barra de entrada no sale. Conflictos segun el .md: 0.|
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpLookback   = 53;                   // lookback
input int      InpRankWindow = 52;                   // rank_window
input double   InpEntryPct   = 0.735310901050875;    // entry_pct
input double   InpExitPct    = 0.40484935577455494;  // exit_pct
input int      InpMaxHold    = 31;                   // max_hold
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Puntuacion s en la posicion `idx` de un array cronologico de cierres.
//--- Usa c[idx-L .. idx]. Falso donde pandas daria NaN.
bool Puntuacion(const double &c[], const int idx, const int L, double &s)
  {
   if(idx - L < 0) return(false);
   double r[];
   ArrayResize(r, L);
   for(int k = 0; k < L; k++)
     {
      double a = c[idx - L + k], b = c[idx - L + k + 1];
      if(a <= 0.0 || b <= 0.0) return(false);
      r[k] = MathLog(b / a);
     }
   double m = 0.0;
   for(int k = 0; k < L; k++) m += r[k];
   m /= L;
   double sc = 0.0;
   for(int k = 0; k < L; k++) sc += (r[k] - m) * (r[k] - m);
   double vol = MathSqrt(sc / (L - 1));
   double denom = vol * MathSqrt((double)L);
   if(denom == 0.0) return(false);
   s = (c[idx] / c[idx - L] - 1.0) / denom;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   int total = InpRankWindow + InpLookback;
   double c[];
   int copiados = CopyClose(_Symbol, _Period, 1, total, c);

   //--- s de la barra actual (ultimo elemento) y de las rank_window-1
   //--- anteriores. El percentil solo existe si todas son validas.
   bool   hay_s = false, hay_pct = false;
   double s_act = 0.0, pct = 0.0;
   if(copiados == total)
     {
      int ult = total - 1;
      hay_s = Puntuacion(c, ult, InpLookback, s_act);
      if(hay_s)
        {
         int cuenta = 0;
         bool completo = true;
         for(int j = 0; j < InpRankWindow; j++)
           {
            double sj = 0.0;
            if(!Puntuacion(c, ult - j, InpLookback, sj)) { completo = false; break; }
            if(sj <= s_act) cuenta++;
           }
         if(completo)
           { pct = (double)cuenta / (double)InpRankWindow; hay_pct = true; }
        }
     }
   else if(copiados >= InpLookback + 1)
     {
      //--- Hay s pero no percentil (calentamiento del rank_window).
      int ult = copiados - 1;
      hay_s = Puntuacion(c, ult, InpLookback, s_act);
     }

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(hay_pct && hay_s && pct >= InpEntryPct && s_act > 0.0)
        { entrada = true; dentro = true; barras = 0; }
     }
   else
     {
      barras++;
      bool decay_exit    = hay_pct && pct < InpExitPct;
      bool negative_exit = hay_s && s_act < 0.0;
      bool time_exit     = barras >= InpMaxHold;
      if(decay_exit || negative_exit || time_exit)
        { salida = true; dentro = false; barras = 0; }
     }

   //--- Conflicto: 0 barras segun el .md. Guarda por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
