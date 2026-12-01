//+------------------------------------------------------------------+
//| CARR_xauusd_4h_ee2de9d3.mq5                                      |
//| Acarreo de convexidad vendida en el oro: compra de la            |
//| continuacion alcista tras compresion de rango, suelta al perder  |
//| la media o a las hold_max barras.                                |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 6 VECES SEGUN EL .md         |
//|   `entries` que devuelve el fuente es la MASCARA CRUDA (sin      |
//|   filtrar por `~exits`); el bucle solo la usa para decidir el    |
//|   estado interno, y dentro del propio bucle el cierre y la       |
//|   reapertura de la MISMA barra se evaluan con dos `if` sueltos   |
//|   (no es un if/elif): si la posicion se cierra, el mismo paso    |
//|   puede reabrirla si la entrada cruda tambien esta activa ahi.   |
//|   El port replica esos dos `if` sin encadenar para que la salida |
//|   coincida barra a barra, y aplica la guarda de conflicto sobre  |
//|   las mascaras finales (que es lo que ejecuta el motor).         |
//|                                                                  |
//| EL PERCENTIL ES rank(pct=True), CON EMPATES PROMEDIADOS          |
//|   No es un simple conteo de "menores o iguales": pandas promedia |
//|   el rango de los valores empatados. rango = menores +           |
//|   (empatados_incl_actual + 1) / 2, y el percentil es rango/n.    |
//|                                                                  |
//| ESTADO PROPIO (posicion + barras desde la entrada): HACE FALTA   |
//| Calentar() sobre la historia desde InpDesde.                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNRango      = 33;                   // n_rango
input double   InpCompPct     = 11.908189156399747;   // comp_pct
input int      InpMaLen       = 113;                  // ma_len
input int      InpHoldMax     = 33;                   // hold_max
input int      InpLookbackPct = 146;                   // lookback_pct
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_posicion = false;
int  g_bars_since_entry = -1;
bool g_caliente = false;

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

//--- (high.rolling(n_rango).max() - low.rolling(n_rango).min()) / close, en `desp`.
bool RangoRelAt(const int desp, double &out)
  {
   double hh[], ll[];
   if(CopyHigh(_Symbol, _Period, desp, InpNRango, hh) != InpNRango) return(false);
   if(CopyLow(_Symbol,  _Period, desp, InpNRango, ll) != InpNRango) return(false);
   double hi = hh[ArrayMaximum(hh)];
   double lo = ll[ArrayMinimum(ll)];
   double c  = iClose(_Symbol, _Period, desp);
   if(c == 0.0) return(false);
   out = (hi - lo) / c;
   return(true);
  }

//--- Percentil rank(pct=True) de rango_rel(desp) dentro de las
//--- lookback_pct barras que terminan en `desp`, con empates promediados.
bool PctRankAt(const int desp, double &out)
  {
   double vals[];
   ArrayResize(vals, InpLookbackPct);
   for(int k = 0; k < InpLookbackPct; k++)
     {
      double v;
      if(!RangoRelAt(desp + k, v)) return(false);
      vals[k] = v;
     }
   double actual = vals[0];
   double menores = 0.0, empatados = 0.0;
   for(int k = 0; k < InpLookbackPct; k++)
     {
      if(vals[k] < actual)      menores++;
      else if(vals[k] == actual) empatados++;
     }
   double rango_avg = menores + (empatados + 1.0) / 2.0;
   out = rango_avg / InpLookbackPct;
   return(true);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   double c2 = iClose(_Symbol, _Period, desp + 1);
   if(c1 <= 0.0) return(false);

   double pct_rank;
   bool hay_rank = PctRankAt(desp, pct_rank);
   double ma;
   bool hay_ma = Media(desp, InpMaLen, ma);

   double comp_threshold = InpCompPct / 100.0;
   bool compresion       = hay_rank && (pct_rank < comp_threshold);
   bool tendencia_alcista = hay_ma && (c1 > ma);
   bool momentum_positivo = (c2 > 0.0) && (c1 > c2);

   bool raw_entry = compresion && tendencia_alcista && momentum_positivo;
   entrada = raw_entry;

   bool below_ma = hay_ma && (c1 < ma);

   //--- Dos `if` sueltos, NO un if/elif: ver la cabecera.
   if(g_en_posicion)
     {
      g_bars_since_entry++;
      if(below_ma || g_bars_since_entry >= InpHoldMax)
        {
         salida = true;
         g_en_posicion = false;
         g_bars_since_entry = -1;
        }
     }

   if(!g_en_posicion && raw_entry)
     {
      g_en_posicion = true;
      g_bars_since_entry = 0;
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
   Print("CARR_ee2de9d3: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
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

   //--- Conflicto: 6 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
