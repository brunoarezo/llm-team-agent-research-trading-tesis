//+------------------------------------------------------------------+
//| MOME_xauusd_4h_47664208.mq5                                      |
//| Momentum de n_mom barras con filtro de persistencia de cierres    |
//| alcistas y de tendencia corta en el oro. Sale por caida dos        |
//| barras seguidas bajo la media corta, por momentum negativo o por   |
//| plazo maximo.                                                     |
//|                                                                   |
//| frac_alza ES UNA FRACCION SOBRE n_pers BARRAS, NO UN CONTEO        |
//|   `(close > close.shift(1)).rolling(n_pers).mean()`: fraccion de  |
//|   barras con cierre por encima del cierre anterior, dentro de la   |
//|   ventana que termina en la barra que decide (incluida).           |
//|                                                                   |
//| LA SALIDA MIRA DOS BARRAS SEGUIDAS BAJO LA MEDIA CORTA             |
//|   `debajo_sma_2 = debajo_sma & debajo_sma.shift(1)`: hace falta    |
//|   que la barra actual Y la anterior esten las dos por debajo de    |
//|   sma_corta.                                                       |
//|                                                                   |
//| ENTRADA Y SALIDA SON MUTUAMENTE EXCLUYENTES POR CONSTRUCCION       |
//|   El fuente usa if/else: solo evalua entrada si no esta en         |
//|   posicion, y solo evalua salida si ya lo esta. Nunca coinciden en |
//|   la misma barra (0 conflictos segun el .md).                      |
//|                                                                   |
//| SIN ESTADO PROPIO ACUMULADO: Calentar() solo repite el if/else     |
//|   para que `en_posicion` y `barras_en_posicion` lleguen correctos   |
//|   al primer OnTick, igual que el resto de la familia.               |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNMom       = 183;                 // n_mom
input int      InpNPers      = 44;                  // n_pers
input double   InpUmbralPers = 0.5364268088068451;  // umbral_pers
input int      InpNCorta     = 31;                  // n_corta
input int      InpHoldMax    = 67;                  // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_calentado = false;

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

//--- close(desp) < sma_corta(desp), con sma_corta terminando en desp.
bool DebajoSma(const int desp, bool &resultado)
  {
   double cl = iClose(_Symbol, _Period, desp);
   if(cl <= 0.0) return(false);
   double ma = 0.0;
   if(!Media(desp, InpNCorta, ma)) return(false);
   resultado = (cl < ma);
   return(true);
  }

bool RetornoMomPositivo(const int desp, bool &pos, bool &neg)
  {
   double c1 = iClose(_Symbol, _Period, desp);
   double c0 = iClose(_Symbol, _Period, desp + InpNMom);
   if(c1 <= 0.0 || c0 <= 0.0) return(false);
   double ret = c1 / c0 - 1.0;
   pos = (ret > 0.0);
   neg = (ret < 0.0);
   return(true);
  }

//--- Fraccion de barras con cierre por encima del cierre anterior,
//--- entre las InpNPers que terminan en `desp` (incluida).
bool FracAlza(const int desp, double &salida)
  {
   int total = InpNPers + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   int conteo = 0;
   for(int k = 1; k < total; k++)
      if(c[k] > c[k - 1]) conteo++;
   salida = (double)conteo / (double)InpNPers;
   return(true);
  }

bool EntradaCruda(const int desp)
  {
   bool mom_pos = false, mom_neg = false;
   if(!RetornoMomPositivo(desp, mom_pos, mom_neg) || !mom_pos)
      return(false);

   double frac = 0.0;
   if(!FracAlza(desp, frac) || frac < InpUmbralPers)
      return(false);

   double cl = iClose(_Symbol, _Period, desp);
   double ma = 0.0;
   if(cl <= 0.0 || !Media(desp, InpNCorta, ma))
      return(false);

   return(cl > ma);
  }

//--- Una barra del bucle del fuente (if/else, mutuamente excluyente).
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   if(!g_en_pos)
     {
      if(EntradaCruda(desp))
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
      return;
     }

   g_barras++;

   bool d1 = false, d2 = false;
   bool hay_d1 = DebajoSma(desp, d1);
   bool hay_d2 = DebajoSma(desp + 1, d2);
   bool debajo_dos = hay_d1 && hay_d2 && d1 && d2;

   bool mom_pos = false, mom_neg = false;
   bool hay_mom = RetornoMomPositivo(desp, mom_pos, mom_neg);
   bool momento_negativo = hay_mom && mom_neg;

   bool salir = debajo_dos || momento_negativo || (g_barras >= InpHoldMax);
   if(salir)
     {
      salida   = true;
      g_en_pos = false;
      g_barras = 0;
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
   Print("MOME_xauusd_47664208: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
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

   //--- Conflicto: 0 barras, mutuamente excluyente por construccion.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
