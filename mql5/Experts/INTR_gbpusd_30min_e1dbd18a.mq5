//+------------------------------------------------------------------+
//| INTR_gbpusd_30min_e1dbd18a.mq5                                   |
//| Provision de liquidez intradia en gbpusd 30min: compra el        |
//| desplome de mas de k_sigma sigmas que ademas marca minimo local  |
//| y llega SIN volumen de tics; suelta al recuperar la media de     |
//| min_n barras o a las hold_max barras.                            |
//|                                                                  |
//| CADA VENTANA LLEVA SU PROPIO shift                               |
//|   roll_std, roll_vol_median y roll_min_close van sobre           |
//|   serie.shift(1), asi que EXCLUYEN la barra que decide; en       |
//|   cambio sma_min_n es close.rolling(min_n).mean() sin desplazar  |
//|   y SI la incluye. El retorno y el volumen comparados son los de |
//|   la propia barra.                                               |
//|                                                                  |
//| LA DESVIACION ES LA DE PANDAS: ddof = 1                          |
//|   .std() divide por n-1, no por n. Con min_periods igual a la    |
//|   ventana, un solo hueco la anula y no hay senal.                |
//|                                                                  |
//| LA MEDIANA DE VOLUMEN ES DE TICS Y DE VENTANA PAR                |
//|   El parquet sembrado lleva el volumen en tick_volume, asi que   |
//|   se lee con CopyTickVolume. Con vol_n par la mediana de pandas  |
//|   es el promedio de los dos valores centrales, no el de abajo.   |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES LA DEL FUENTE Y SE CALIENTA             |
//|   bars_held = i - entry_bar, asi que la barra de entrada NO      |
//|   comprueba salida. El tester adelanta el arranque unas 100      |
//|   barras sin disparar OnTick: Calentar() las repasa acotadas a   |
//|   InpDesde y sin operar.                                         |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input double   InpKSigma  = 1.558298520327391;  // k_sigma
input int      InpVolN    = 30;                 // vol_n
input int      InpMinN    = 14;                 // min_n
input int      InpHoldMax = 20;                 // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Mediana al estilo de pandas: con n par, promedio de los dos centrales.
double Mediana(double &v[], const int n)
  {
   ArraySort(v);
   if((n % 2) == 1)
      return(v[n / 2]);
   return((v[n / 2 - 1] + v[n / 2]) / 2.0);
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   bool re = false, rx = false;

   if(InpVolN >= 2 && InpMinN >= 1)
     {
      //--- Cierres para el retorno y para la desviacion desplazada.
      int nc = InpVolN + 2;
      double c[];
      bool hay_c = (CopyClose(_Symbol, _Period, desp, nc, c) == nc);

      if(hay_c && c[nc - 2] != 0.0)
        {
         double ret = c[nc - 1] / c[nc - 2] - 1.0;

         //--- returns.shift(1).rolling(vol_n).std(), ddof = 1.
         double r[];
         ArrayResize(r, InpVolN);
         bool hay_r = true;
         for(int j = 1; j <= InpVolN; j++)
           {
            double base = c[nc - 2 - j];
            if(base == 0.0) { hay_r = false; break; }
            r[j - 1] = c[nc - 1 - j] / base - 1.0;
           }

         if(hay_r)
           {
            double suma = 0.0;
            for(int k = 0; k < InpVolN; k++) suma += r[k];
            double media = suma / InpVolN;
            double acum = 0.0;
            for(int k = 0; k < InpVolN; k++)
               acum += (r[k] - media) * (r[k] - media);
            double sigma = MathSqrt(acum / (InpVolN - 1));

            //--- Mediana de volumen de tics de las vol_n barras previas.
            long vl[];
            bool hay_v = (CopyTickVolume(_Symbol, _Period, desp, InpVolN + 1, vl)
                          == InpVolN + 1);
            //--- Minimo de cierre previo y media que SI incluye la barra.
            double cm[];
            bool hay_m = (CopyClose(_Symbol, _Period, desp, InpMinN + 1, cm)
                          == InpMinN + 1);

            if(hay_v && hay_m)
              {
               double vv[];
               ArrayResize(vv, InpVolN);
               for(int k = 0; k < InpVolN; k++) vv[k] = (double)vl[k];
               double mediana = Mediana(vv, InpVolN);

               double minimo = cm[0];
               for(int k = 1; k < InpMinN; k++)
                  if(cm[k] < minimo) minimo = cm[k];

               double sm = 0.0;
               for(int k = 1; k <= InpMinN; k++) sm += cm[k];
               double sma = sm / InpMinN;

               double vol_actual = (double)vl[InpVolN];

               re = (ret < -InpKSigma * sigma)
                    && (vol_actual < mediana)
                    && (c1 < minimo);
               rx = (c1 > sma);
              }
           }
        }
     }

   //--- Maquina de estados del fuente: la barra de entrada no comprueba
   //--- salida porque bars_held vale cero en ella.
   if(g_en_pos)
     {
      g_barras++;
      if(rx || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
        }
     }
   else
     {
      if(re)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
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
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("INTR_e1dbd18a: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ")");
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
   if(!EvaluarBarra(1, entrada, salida))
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
