//+------------------------------------------------------------------+
//| LIQU_usdcad_1h_37ea83c8.mq5                                      |
//| Prima de iliquidez en la franja de minima actividad de usdcad:   |
//| compra el retroceso bajista de una barra con tics por debajo de |
//| su percentil 40 historico, en una hora que el dia anterior caia |
//| en el cuartil mas bajo de actividad. Sale a las hold_bars barras,|
//| al recuperar la apertura de la barra de entrada o por stop de    |
//| stop_atr ATR horarios bajo su cierre.                            |
//|                                                                  |
//| TODO SE MIDE POR HORA DEL DIA, CON LAS OCURRENCIAS PASADAS       |
//|   `_hour_causal_rolling`: para cada barra, las ultimas N barras  |
//|   ANTERIORES con su misma hora (groupby(hora).shift(1) y despues |
//|   rolling). Con la semantica exacta de pandas, medida contra el  |
//|   fuente con un espejo barra a barra (0 diferencias):            |
//|   - media de volumen y ATR horario usan np.mean, que da NaN si   |
//|     la ventana toca el NaN del shift: hacen falta N ocurrencias  |
//|     previas COMPLETAS (54 de volumen, 14 de TR);                 |
//|   - el percentil 40 usa np.nanpercentile, que salta ese NaN:     |
//|     ventana parcial desde max(5, N/4) = 13 ocurrencias, y        |
//|     interpolacion lineal en la posicion 0,4*(m-1).               |
//|   El TR es el de cada barra contra el cierre de la barra previa  |
//|   (cualquier hora); la primera de la historia vale H-L.          |
//|                                                                  |
//| EL CUARTIL ES DEL DIA DE DATOS ANTERIOR, ENTRE SUS HORAS         |
//|   `_hour_quartile_rank_causal`: pivote fecha x hora de la media  |
//|   de volumen, rank(axis=1, pct=True) con rango PROMEDIO entre    |
//|   las horas con dato de ese dia, y shift(1) de filas: el dia     |
//|   anterior CON DATOS. Si la hora de la barra no existe ese dia   |
//|   (dia corto) o su media es NaN, el rango es NaN y no hay        |
//|   entrada. Condicion: rango <= 0,25.                             |
//|                                                                  |
//| VOLUMEN = VOLUMEN DE TICS. CopyTickVolume sobre un array local   |
//|   sin ArraySetAsSeries llena en orden ASCENDENTE: [n-1] es la    |
//|   barra que decide (decisions/0165, punto 1).                    |
//|                                                                  |
//| Las condiciones de entrada se evaluan de la mas barata a la mas  |
//| cara (ATR horario, percentil, cuartil): es un AND sin efectos.   |
//| MAQUINA DE ESTADOS if/else: 0 conflictos medidos en Python.      |
//| Estado propio (posicion, apertura, cierre y ATR de la entrada,   |
//| barras): Calentar() desde InpDesde.                              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpLookbackDias = 54;                   // lookback_dias
input double   InpRetMin       = 0.7525375891334039;   // ret_min
input int      InpHoldBars     = 8;                    // hold_bars
input double   InpStopAtr      = 2.695013639489095;    // stop_atr
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define ATR_HORA_N   14        // ventana fija del ATR horario en el fuente
#define TOPE_BLOQUE  200000

CTesisArnes arnes;

bool   g_en_posicion = false;
int    g_barras      = 0;
double g_entry_open  = 0.0;
double g_entry_close = 0.0;
double g_entry_atr   = 0.0;
bool   g_caliente    = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int      Hora(const datetime t) { return((int)((t % 86400) / 3600)); }
datetime Dia(const datetime t)  { return(t - (t % 86400)); }

//--- Bloque de hasta `k` barras que termina en `desp`, en orden ASCENDENTE
//--- ([0] la mas vieja, [n-1] la barra `desp`). `principio` dice si llega
//--- a la primera barra de la historia.
int Bloque(const int desp, const int k, datetime &t[], long &v[], double &h[],
           double &l[], double &c[], bool &principio)
  {
   int total = Bars(_Symbol, _Period);
   int n = MathMin(k, total - desp);
   if(n <= 0) return(0);
   principio = (n == total - desp);
   if(CopyTime(_Symbol,       _Period, desp, n, t) != n) return(0);
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(0);
   if(CopyHigh(_Symbol,       _Period, desp, n, h) != n) return(0);
   if(CopyLow(_Symbol,        _Period, desp, n, l) != n) return(0);
   if(CopyClose(_Symbol,      _Period, desp, n, c) != n) return(0);
   return(n);
  }

//--- Hasta `cuantas` posiciones ANTERIORES a `j` con la misma hora, de la
//--- mas reciente a la mas vieja. Devuelve cuantas encontro.
int Previas(const datetime &t[], const int j, const int cuantas, int &idx[])
  {
   ArrayResize(idx, cuantas);
   int hora = Hora(t[j]);
   int m = 0;
   for(int p = j - 1; p >= 0 && m < cuantas; p--)
      if(Hora(t[p]) == hora) { idx[m] = p; m++; }
   return(m);
  }

double TrEn(const double &h[], const double &l[], const double &c[], const int p)
  {
   double rango = h[p] - l[p];
   if(p == 0) return(rango);   // solo se llama con p == 0 si es la primera de la historia
   double q = c[p - 1];
   return(MathMax(rango, MathMax(MathAbs(h[p] - q), MathAbs(l[p] - q))));
  }

//--- ATR horario de la barra `desp`: media de los TR de sus 14
//--- ocurrencias previas de la misma hora. Falso = NaN.
bool AtrHora(const int desp, double &out)
  {
   datetime t[]; long v[]; double h[], l[], c[]; int idx[];
   bool principio = false;
   for(int k = 24 * (ATR_HORA_N + 8); k <= 2 * TOPE_BLOQUE; k *= 2)
     {
      int n = Bloque(desp, k, t, v, h, l, c, principio);
      if(n <= 0) return(false);
      int m = Previas(t, n - 1, ATR_HORA_N, idx);
      //--- La ocurrencia en el indice 0 necesita el cierre previo, que
      //--- solo falta de verdad al principio de la historia.
      bool completo = (m == ATR_HORA_N) && (idx[m - 1] > 0 || principio);
      if(!completo && !principio && k < TOPE_BLOQUE) continue;
      if(m < ATR_HORA_N || !completo) return(false);
      double suma = 0.0;
      for(int q = 0; q < m; q++) suma += TrEn(h, l, c, idx[q]);
      out = suma / ATR_HORA_N;
      return(true);
     }
   return(false);
  }

//--- Percentil 40 (np.nanpercentile, lineal) del volumen de tics de las
//--- hasta lookback_dias ocurrencias previas de la hora; minimo
//--- max(5, lookback_dias / 4) ocurrencias. Falso = NaN.
bool P40Volumen(const int desp, double &out)
  {
   datetime t[]; long v[]; double h[], l[], c[]; int idx[];
   bool principio = false;
   int minimo = MathMax(5, InpLookbackDias / 4);
   for(int k = 24 * (InpLookbackDias + 12); k <= 2 * TOPE_BLOQUE; k *= 2)
     {
      int n = Bloque(desp, k, t, v, h, l, c, principio);
      if(n <= 0) return(false);
      int m = Previas(t, n - 1, InpLookbackDias, idx);
      if(m < InpLookbackDias && !principio && k < TOPE_BLOQUE) continue;
      if(m < minimo) return(false);
      double s[];
      ArrayResize(s, m);
      for(int q = 0; q < m; q++) s[q] = (double)v[idx[q]];
      ArraySort(s);
      double posicion = 0.4 * (m - 1);
      int a = (int)MathFloor(posicion);
      double f = posicion - a;
      out = (a + 1 >= m) ? s[a] : s[a] + (s[a + 1] - s[a]) * f;
      return(true);
     }
   return(false);
  }

//--- Media del volumen de las lookback_dias ocurrencias previas de la
//--- barra `j` del bloque. Falso = NaN (faltan ocurrencias completas) y
//--- `agrandar` = el bloque no alcanzo sin llegar al principio.
bool MediaVolHora(const datetime &t[], const long &v[], const int j,
                  const bool principio, double &out, bool &agrandar)
  {
   int idx[];
   int m = Previas(t, j, InpLookbackDias, idx);
   if(m < InpLookbackDias)
     {
      if(!principio) agrandar = true;
      return(false);
     }
   double suma = 0.0;
   for(int q = 0; q < m; q++) suma += (double)v[idx[q]];
   out = suma / InpLookbackDias;
   return(true);
  }

//--- Rango percentil (promedio en empates) de la hora de la barra `desp`
//--- entre las horas del dia de datos anterior, sobre la media de volumen
//--- de cada una. Falso = NaN.
bool CuartilHora(const int desp, double &out)
  {
   datetime t[]; long v[]; double h[], l[], c[];
   bool principio = false;
   for(int k = 24 * (InpLookbackDias + 16); k <= 2 * TOPE_BLOQUE; k *= 2)
     {
      int n = Bloque(desp, k, t, v, h, l, c, principio);
      if(n <= 0) return(false);
      bool puede_crecer = !principio && k < TOPE_BLOQUE;
      int j = n - 1;

      //--- primera barra del dia de la barra que decide
      int s = j;
      while(s > 0 && Dia(t[s - 1]) == Dia(t[j])) s--;
      if(s == 0) { if(puede_crecer) continue; return(false); }
      //--- el dia de datos anterior: [a, z]
      int z = s - 1, a = z;
      while(a > 0 && Dia(t[a - 1]) == Dia(t[z])) a--;
      if(a == 0 && puede_crecer) continue;

      int hora = Hora(t[j]);
      bool agrandar = false, hay_actual = false;
      double actual = 0.0;
      double vals[];
      ArrayResize(vals, z - a + 1);
      int nv = 0;
      for(int p = a; p <= z; p++)
        {
         double x;
         if(!MediaVolHora(t, v, p, principio, x, agrandar)) continue;
         vals[nv] = x; nv++;
         if(Hora(t[p]) == hora) { actual = x; hay_actual = true; }
        }
      if(agrandar && puede_crecer) continue;
      if(!hay_actual) return(false);

      int menores = 0, iguales = 0;
      for(int q = 0; q < nv; q++)
        {
         if(vals[q] < actual) menores++;
         else if(vals[q] == actual) iguales++;
        }
      out = (menores + (iguales + 1) / 2.0) / nv;
      return(true);
     }
   return(false);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double o1 = iOpen(_Symbol,  _Period, desp);
   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   if(!g_en_posicion)
     {
      double atr_h;
      if(!AtrHora(desp, atr_h)) return(true);
      if(!(o1 - c1 > InpRetMin * atr_h)) return(true);

      double p40;
      if(!P40Volumen(desp, p40)) return(true);
      double vol = (double)iTickVolume(_Symbol, _Period, desp);
      if(!(vol < p40)) return(true);

      double rango;
      if(!CuartilHora(desp, rango)) return(true);
      if(!(rango <= 0.25)) return(true);

      entrada = true;
      g_en_posicion = true;
      g_barras      = 0;
      g_entry_open  = o1;
      g_entry_close = c1;
      g_entry_atr   = atr_h;
     }
   else
     {
      g_barras++;
      bool por_tiempo  = (g_barras >= InpHoldBars);
      bool recupera    = (c1 > g_entry_open);
      bool stop        = (g_entry_atr > 0.0) && (c1 < g_entry_close - InpStopAtr * g_entry_atr);
      if(por_tiempo || recupera || stop)
        {
         salida = true;
         g_en_posicion = false;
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
      if(Procesar(desp, e, s)) repasadas++;
     }
   Print("LIQU_37ea83c8: calentamiento sobre ", repasadas, " barras previas (en_posicion=",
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

   //--- Conflicto: 0 barras medidas en Python. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
