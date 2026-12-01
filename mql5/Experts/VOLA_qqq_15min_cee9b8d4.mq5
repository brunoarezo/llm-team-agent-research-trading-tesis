//+------------------------------------------------------------------+
//| VOLA_qqq_15min_cee9b8d4.mq5                                      |
//| Ruptura de compresion en QQQ a 15 min: la barra anterior tenia   |
//| el rango de vent_rango barras en o bajo su percentil             |
//| pct_compresion de las ultimas vent_hist, y la barra que decide   |
//| cierra sobre el maximo previo, con volumen sobre su media previa |
//| y sobre la media de ma_regimen cierres. Nunca en la primera      |
//| barra del dia. Sale si un cierre vuelve bajo el nivel roto o a   |
//| las hold_bars barras.                                            |
//|                                                                  |
//| LAS SALIDAS SON LA UNION DE LAS VENTANAS DE TODAS LAS ENTRADAS   |
//|   El fuente recorre CADA entrada cruda (tambien las que el motor |
//|   ignora porque ya esta comprado) y marca su salida: el primer   |
//|   cierre j en (i, i+hold] bajo max_prev[i], o i+hold. `exits` es |
//|   la union. Una entrada ignorada puede cerrar antes la posicion  |
//|   abierta. Medido: 484 entradas, 320 operaciones, 164 entradas   |
//|   ignoradas; si solo contara la ventana de la entrada abierta,   |
//|   172 operaciones cambiarian. El port lleva una lista de         |
//|   pendientes (nivel y barras de cada entrada cruda), sin gatear  |
//|   por el estado del arnes.                                       |
//|                                                                  |
//| EL PERCENTIL ES np.nanpercentile LINEAL                          |
//|   Posicion (n-1)*q con q = pct/100, y el _lerp de numpy (rama    |
//|   b - d*(1-g) cuando g >= 0,5). La ventana nunca trae NaN: el    |
//|   umbral existe desde que hay vent_hist rangos completos         |
//|   (vent_rango + vent_hist - 1 barras). `rango <= umbral` empata  |
//|   1101 veces, pero solo contra valores exactos de la ventana:    |
//|   con g != 0 el valor interpolado cae estrictamente entre dos    |
//|   rangos distintos.                                              |
//|                                                                  |
//| VENTANAS                                                         |
//|   comprimido_prev = comprimido de la barra desp+1;               |
//|   max_prev y vol_media_prev terminan en desp+1 (shift(1));       |
//|   la media de regimen incluye la barra que decide.               |
//|   Volumen = volumen de tics; CopyXxx sobre arrays locales sin    |
//|   ArraySetAsSeries: [n-1] es la barra mas reciente (0165).       |
//|                                                                  |
//| PRIMERA BARRA DE LA SESION = FECHA NATURAL DISTINTA DE LA BARRA  |
//|   ANTERIOR DE LA SERIE (df.index.normalize() != shift(1)); sin   |
//|   barra anterior cuenta como primera. No hay tabla de sesiones:  |
//|   las barras de QQQ van de 16:30 a 22:45 (hora del servidor),   |
//|   igual que en los ports de MSFT/AMZN/NVDA.                      |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 1 VEZ (2021-12-27 17:15).    |
//|   La guarda ignora las dos; la entrada igual abre su ventana.    |
//|                                                                  |
//| Calentar(): la lista de pendientes solo depende de las ultimas   |
//| hold_bars barras, asi que se repasa ese tramo (acotado a          |
//| InpDesde) sin operar.                                            |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVentRango     = 40;    // vent_rango
input int      InpPctCompresion = 44;    // pct_compresion
input int      InpVentHist      = 199;   // vent_hist
input int      InpMaRegimen     = 77;    // ma_regimen
input int      InpHoldBars      = 27;    // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define TOPE_PENDIENTES 512

CTesisArnes arnes;

double g_pend_nivel[TOPE_PENDIENTES];   // max_prev de cada entrada cruda
int    g_pend_barras[TOPE_PENDIENTES];  // barras transcurridas desde ella
int    g_n_pend    = 0;
bool   g_caliente  = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

long DiaDe(const datetime t) { return((long)t / 86400); }

//--- np.nanpercentile(x, pct) lineal sobre `n` valores sin NaN.
double PercentilNumpy(const double &valores[], const int n, const double q)
  {
   double v[];
   ArrayResize(v, n);
   for(int k = 0; k < n; k++) v[k] = valores[k];
   ArraySort(v);
   double pos = (n - 1) * q;
   if(pos >= n - 1) return(v[n - 1]);
   if(pos < 0.0)    return(v[0]);
   int lo = (int)MathFloor(pos);
   double g = pos - lo;
   double a = v[lo], b = v[lo + 1];
   double d = b - a;
   if(g >= 0.5) return(b - d * (1.0 - g));
   return(a + d * g);
  }

//--- comprimido de la barra `p`: rango(p) <= percentil de los vent_hist
//--- rangos que terminan en p. Falso tambien si falta historia (NaN).
bool Comprimido(const int p)
  {
   int n = InpVentHist + InpVentRango - 1;
   double h[], l[];
   if(CopyHigh(_Symbol, _Period, p, n, h) != n) return(false);
   if(CopyLow(_Symbol,  _Period, p, n, l) != n) return(false);
   double r[];
   ArrayResize(r, InpVentHist);
   for(int k = 0; k < InpVentHist; k++)
     {
      double mx = h[k], mn = l[k];
      for(int j = k + 1; j < k + InpVentRango; j++)
        {
         if(h[j] > mx) mx = h[j];
         if(l[j] < mn) mn = l[j];
        }
      r[k] = mx - mn;
     }
   double umbral = PercentilNumpy(r, InpVentHist, InpPctCompresion / 100.0);
   return(r[InpVentHist - 1] <= umbral);
  }

//--- Entrada cruda en la barra `desp`; `nivel` = max_prev de esa barra.
bool Senal(const int desp, double &nivel)
  {
   datetime t  = iTime(_Symbol, _Period, desp);
   datetime tp = iTime(_Symbol, _Period, desp + 1);
   if(t == 0 || tp == 0) return(false);          // sin barra anterior: primera
   if(DiaDe(t) != DiaDe(tp)) return(false);      // primera barra del dia

   double c = iClose(_Symbol, _Period, desp);

   double h[];
   if(CopyHigh(_Symbol, _Period, desp + 1, InpVentRango, h) != InpVentRango) return(false);
   double max_prev = h[ArrayMaximum(h)];
   if(!(c > max_prev)) return(false);

   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp + 1, InpVentRango, v) != InpVentRango) return(false);
   double suma_v = 0.0;
   for(int k = 0; k < InpVentRango; k++) suma_v += (double)v[k];
   double vol = (double)iTickVolume(_Symbol, _Period, desp);
   if(!(vol > suma_v / InpVentRango)) return(false);

   double cs[];
   if(CopyClose(_Symbol, _Period, desp, InpMaRegimen, cs) != InpMaRegimen) return(false);
   double suma_c = 0.0;
   for(int k = 0; k < InpMaRegimen; k++) suma_c += cs[k];
   if(!(c > suma_c / InpMaRegimen)) return(false);

   //--- La mas cara al final: es un AND sin efectos.
   if(!Comprimido(desp + 1)) return(false);

   nivel = max_prev;
   return(true);
  }

//--- Una barra del bucle: resuelve las ventanas pendientes con el cierre
//--- de `desp` y abre la de la entrada cruda, si la hay.
void Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;
   double c = iClose(_Symbol, _Period, desp);

   int quedan = 0;
   for(int k = 0; k < g_n_pend; k++)
     {
      int barras = g_pend_barras[k] + 1;
      if(c < g_pend_nivel[k] || barras >= InpHoldBars)
        {
         salida = true;
         continue;
        }
      g_pend_nivel[quedan]  = g_pend_nivel[k];
      g_pend_barras[quedan] = barras;
      quedan++;
     }
   g_n_pend = quedan;

   double nivel = 0.0;
   if(Senal(desp, nivel))
     {
      entrada = true;
      if(g_n_pend < TOPE_PENDIENTES)
        {
         g_pend_nivel[g_n_pend]  = nivel;
         g_pend_barras[g_n_pend] = 0;
         g_n_pend++;
        }
      else
         Print("VOLA_qqq_cee9b8d4: tope de pendientes alcanzado");
     }
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int desde = MathMin(total - 1, InpHoldBars + 1);
   int repasadas = 0;
   for(int desp = desde; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      Procesar(desp, e, s);
      repasadas++;
     }
   Print("VOLA_qqq_cee9b8d4: calentamiento sobre ", repasadas, " barras previas (pendientes=",
         g_n_pend, ")");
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
   Procesar(1, entrada, salida);

   //--- Conflicto: 1 barra en Python. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
