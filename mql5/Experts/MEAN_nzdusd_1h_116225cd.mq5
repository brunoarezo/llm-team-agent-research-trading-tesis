//+------------------------------------------------------------------+
//| MEAN_nzdusd_1h_116225cd.mq5                                      |
//| Reversion de la dislocacion de actividad del nzdusd: compra la   |
//| barra que cae mucho en terminos de su propia volatilidad pero    |
//| con pocos tics y por debajo de la media; suelta al superar el    |
//| cierre de la barra anterior a la entrada o por plazo.            |
//|                                                                  |
//| LA REFERENCIA DE SALIDA ES EL CIERRE DE LA BARRA ANTERIOR        |
//|   `ref_close = close[i-1]` en la barra de entrada, no el cierre  |
//|   de esa barra ni el precio de ejecucion. Se congela al entrar y |
//|   no se toca hasta la salida: `close[i] > ref_close` estricto.   |
//|                                                                  |
//| EL PLAZO SE MIDE CONTRA EL INDICE DE LA ENTRADA                  |
//|   `bars_held = i - entry_idx`, evaluado en el `else`, asi que la |
//|   primera barra que puede cerrar es la siguiente a la entrada    |
//|   (bars_held = 1). De ahi los 0 conflictos del `.md`: el if/else |
//|   impide que una barra sea entrada y salida a la vez.            |
//|                                                                  |
//| LA DESVIACION ES MUESTRAL Y LA VENTANA INCLUYE LA BARRA ACTUAL   |
//|   `ret.rolling(vol_n).std()` -> ddof = 1 y min_periods = vol_n,  |
//|   sobre los retornos de las vol_n barras que terminan en la que  |
//|   decide. Como ret[0] es NaN, el primer valor util cae en la     |
//|   barra vol_n: aqui se exige la ventana completa de cierres.     |
//|   El volumen relativo usa la misma ventana, tambien con la barra |
//|   actual dentro, y es volumen de TICS (`CopyTickVolume`).        |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick. Calentar() repasa por EvaluarBarra las barras de       |
//|   [InpDesde, barra 1) sin operar; se acota a InpDesde porque en  |
//|   la etapa 2 el broker tiene historia anterior al parquet.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpVolN      = 45;                  // vol_n
input double   InpRetUmbral = 1.324256523577507;   // ret_umbral
input double   InpVolUmbral = 0.7230668191553231;  // vol_umbral
input int      InpMaN       = 24;                  // ma_n
input int      InpHoldMax   = 20;                  // hold_max
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnes arnes;

bool   g_en_pos    = false;
int    g_barras    = 0;        // i - entry_idx
double g_ref       = 0.0;      // ref_close congelado al entrar
bool   g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- raw_entry de la barra cerrada `desp`: las tres condiciones crudas.
bool CondEntrada(const int desp)
  {
   int necesarios = InpVolN + 1;
   int total = (InpMaN > necesarios) ? InpMaN : necesarios;
   if(InpVolN < 2 || InpMaN < 1)
      return(false);

   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total)
      return(false);
   int last = total - 1;
   double cierre = c[last];
   if(cierre <= 0.0)
      return(false);

   //--- Retornos de la ventana: ret[k] = c[k]/c[k-1] - 1.
   double suma = 0.0;
   for(int k = last - InpVolN + 1; k <= last; k++)
     {
      if(c[k - 1] <= 0.0) return(false);
      suma += c[k] / c[k - 1] - 1.0;
     }
   double media = suma / InpVolN;

   double acum = 0.0;
   for(int k = last - InpVolN + 1; k <= last; k++)
     {
      double r = c[k] / c[k - 1] - 1.0;
      acum += (r - media) * (r - media);
     }
   double desv = MathSqrt(acum / (InpVolN - 1));   // ddof = 1
   //--- Con desviacion nula el cociente seria +-inf o NaN; ninguna de las
   //--- dos ramas dispara una senal estable, asi que no se emite.
   if(desv <= 0.0)
      return(false);

   double ret = c[last] / c[last - 1] - 1.0;
   if(!(ret / desv < -InpRetUmbral))
      return(false);

   //--- Volumen de tics: media de la MISMA ventana, barra actual incluida.
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, InpVolN, v) != InpVolN)
      return(false);
   double sv = 0.0;
   for(int k = 0; k < InpVolN; k++)
      sv += (double)v[k];
   double vmed = sv / InpVolN;
   if(vmed <= 0.0)
      return(false);
   if(!((double)v[InpVolN - 1] / vmed < InpVolUmbral))
      return(false);

   double sm = 0.0;
   for(int k = last - InpMaN + 1; k <= last; k++)
      sm += c[k];
   double ma = sm / InpMaN;

   return(cierre < ma);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return;

   if(!g_en_pos)
     {
      if(CondEntrada(desp))
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
         double previo = iClose(_Symbol, _Period, desp + 1);
         g_ref = (previo > 0.0) ? previo : cierre;   // close[i-1], o close[i] en i = 0
        }
     }
   else
     {
      g_barras++;
      if(cierre > g_ref || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
  }

//--- Barras cerradas de [InpDesde, barra 1), de la mas vieja a la mas
//--- nueva, solo para formar el estado: aqui no se opera.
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
   Print("MEAN_116225cd: calentamiento sobre ", repasadas, " barras previas (dentro=",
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

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
