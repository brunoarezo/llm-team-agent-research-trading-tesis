//+------------------------------------------------------------------+
//| REVE_xtiusd_1h_1833ce8f.mq5                                      |
//| Absorcion del agotamiento de liquidacion en el crudo: tras un    |
//| tramo de caida de n_look barras cuyo minimo se hizo con un pico  |
//| de tics, compra la primera barra que no perfora ese minimo y ya  |
//| viene con menos actividad, siempre que la volatilidad este en un |
//| regimen bajo. Suelta al superar el maximo del tramo, al perder   |
//| el minimo menos un ATR, o por plazo.                             |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 3 VECES                      |
//|   `entries` es la serie CRUDA del disparo (743 senales para 286  |
//|   operaciones): el bucle solo filtra las salidas. En esas 3      |
//|   barras el motor no abre ni cierra, pero la maquina de estados  |
//|   del fuente SI se pone plana. Se replica tal cual: el estado    |
//|   interno queda desalineado del arnes a proposito, que es lo     |
//|   que hace VectorBT al ejecutar sobre las series ya calculadas.  |
//|                                                                  |
//| DOS CUANTILES MOVILES CON INTERPOLACION LINEAL                   |
//|   `volume.shift(1).rolling(200).quantile(pct_vol)` y             |
//|   `(atr/close).shift(1).rolling(500).quantile(pct_vol_regimen)`: |
//|   los dos EXCLUYEN la barra que decide y los dos usan la         |
//|   interpolacion lineal por defecto de pandas, no el elemento     |
//|   mas cercano. El de regimen obliga a reconstruir 500 ATR de 24  |
//|   barras: se hace en una pasada con suma corrediza, y solo       |
//|   cuando las condiciones baratas ya se cumplieron.               |
//|                                                                  |
//| EL MINIMO DEL TRAMO SE BUSCA CON EMPATE AL MAS ANTIGUO           |
//|   `len(arr)-1-np.argmin(arr)` sobre la ventana n_look+1          |
//|   ordenada de vieja a nueva: np.argmin devuelve la PRIMERA       |
//|   aparicion, o sea la barra mas vieja del empate, y ese offset   |
//|   elige de que barra se lee el volumen del climax. Si el minimo  |
//|   es la barra actual el offset es 0 y `volume < vol_en_min` no   |
//|   puede cumplirse: la senal exige que el minimo sea anterior.    |
//|   `low >= min_tramo` es siempre cierto cuando la ventana existe  |
//|   (min_tramo la incluye); se deja escrito igual que el fuente.   |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DE 24 Y NO ES PARAMETRO                   |
//|   `tr.rolling(24, min_periods=24).mean()`, con la barra actual   |
//|   dentro. El 24 y el factor 1.0 del stop estan escritos en el    |
//|   fuente: van como #define, no como input.                       |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick. Calentar() repasa [InpDesde, barra 1) sin operar; se   |
//|   acota a InpDesde porque en la etapa 2 el broker tiene historia |
//|   anterior al parquet.                                           |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNLook          = 7;                   // n_look
input double   InpKAtr           = 0.92930357449374;    // k_atr
input double   InpPctVol         = 0.8987110077678017;  // pct_vol
input double   InpPctVolRegimen  = 0.5864283870795481;  // pct_vol_regimen
input int      InpHoldMax        = 43;                  // hold_max
input string   InpSalida         = "trades_mt5.csv";
input datetime InpDesde          = D'2018.01.01';
input datetime InpHasta          = D'2026.05.09';

#define ATR_N        24
#define VENTANA_VOL  200
#define VENTANA_REG  500
#define STOP_ATR     1.0

CTesisArnes arnes;

bool   g_en_pos    = false;
int    g_barras    = 0;
double g_min_ent   = TESIS_VACIO;
double g_max_ent   = TESIS_VACIO;
double g_atr_ent   = TESIS_VACIO;
bool   g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Cuantil de pandas (interpolacion lineal) sobre un array YA ordenado.
double CuantilLineal(const double &v[], const int n, const double q)
  {
   if(n <= 0)
      return(TESIS_VACIO);
   if(n == 1)
      return(v[0]);
   double pos = q * (n - 1);
   if(pos <= 0.0)
      return(v[0]);
   if(pos >= n - 1)
      return(v[n - 1]);
   int lo = (int)MathFloor(pos);
   double frac = pos - lo;
   return(v[lo] + frac * (v[lo + 1] - v[lo]));
  }

//--- ATR de media SIMPLE de ATR_N barras terminando en `desp` (la incluye).
bool AtrEn(const int desp, double &salida)
  {
   salida = TESIS_VACIO;
   int total = ATR_N + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double s = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      s += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = s / ATR_N;
   return(true);
  }

//--- Cuantil de los VENTANA_VOL volumenes de tics ANTERIORES a `desp`.
bool CuantilVolumen(const int desp, const double q, double &salida)
  {
   salida = TESIS_VACIO;
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp + 1, VENTANA_VOL, v) != VENTANA_VOL)
      return(false);
   double d[];
   ArrayResize(d, VENTANA_VOL);
   for(int k = 0; k < VENTANA_VOL; k++)
      d[k] = (double)v[k];
   ArraySort(d);
   salida = CuantilLineal(d, VENTANA_VOL, q);
   return(true);
  }

//--- Cuantil de los VENTANA_REG valores de atr/close ANTERIORES a `desp`.
//--- Reconstruye el TR de la ventana y el ATR de ATR_N con suma corrediza.
//--- Si la barra mas vieja disponible ES la primera de la serie, su TR vale
//--- high - low (no hay cierre previo), que es lo que hace pandas: eso da
//--- los 500 valores con una barra menos de historia.
bool CuantilRegimen(const int desp, const double q, double &salida)
  {
   salida = TESIS_VACIO;
   int quiero = VENTANA_REG + ATR_N;                  // 524
   int disponibles = Bars(_Symbol, _Period) - (desp + 1);
   int n = (disponibles < quiero) ? disponibles : quiero;
   if(n < quiero - 1)
      return(false);

   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp + 1, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desp + 1, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desp + 1, n, c) != n) return(false);

   bool arranque = (n < quiero);      // la mas vieja es la primera de la serie
   double tr[];
   ArrayResize(tr, n);
   tr[0] = arranque ? (h[0] - l[0]) : 0.0;
   for(int a = 1; a < n; a++)
     {
      double p = c[a - 1];
      tr[a] = MathMax(h[a] - l[a], MathMax(MathAbs(h[a] - p), MathAbs(l[a] - p)));
     }

   int ini = arranque ? 0 : 1;        // primer indice con TR conocido
   double vals[];
   ArrayResize(vals, VENTANA_REG);
   int m = 0;
   double suma = 0.0;
   for(int a = ini; a < n; a++)
     {
      suma += tr[a];
      if(a - ini >= ATR_N)
         suma -= tr[a - ATR_N];
      if(a - ini >= ATR_N - 1)
        {
         if(c[a] <= 0.0 || m >= VENTANA_REG)
            return(false);
         vals[m] = (suma / ATR_N) / c[a];
         m++;
        }
     }
   if(m != VENTANA_REG)
      return(false);

   ArraySort(vals);
   salida = CuantilLineal(vals, VENTANA_REG, q);
   return(true);
  }

//--- `disparo` del fuente en la barra cerrada `desp`. Devuelve ademas los
//--- tres valores que congela la maquina de estados al entrar. Las
//--- condiciones se comprueban de la mas barata a la mas cara: el resultado
//--- es el mismo porque todas van con AND.
bool Disparo(const int desp, double &min_tramo, double &max_tramo, double &atr_i)
  {
   min_tramo = TESIS_VACIO;
   max_tramo = TESIS_VACIO;
   atr_i     = TESIS_VACIO;
   if(InpNLook < 1)
      return(false);

   double cierre  = iClose(_Symbol, _Period, desp);
   double c_tramo = iClose(_Symbol, _Period, desp + InpNLook);
   if(cierre <= 0.0 || c_tramo <= 0.0)
      return(false);

   //--- en_caida: el tramo cae mas que k_atr veces el ATR relativo de la
   //--- barra anterior al tramo.
   double atr_prev = 0.0;
   if(!AtrEn(desp + InpNLook, atr_prev))
      return(false);
   double umbral    = -InpKAtr * (atr_prev / c_tramo);
   double ret_tramo = cierre / c_tramo - 1.0;
   if(!(ret_tramo < umbral))
      return(false);

   //--- Ventana del tramo: n_look+1 barras, la actual incluida.
   int w = InpNLook + 1;
   double lo[], hi[];
   if(CopyLow(_Symbol,  _Period, desp, w, lo) != w) return(false);
   if(CopyHigh(_Symbol, _Period, desp, w, hi) != w) return(false);
   int p = 0;
   double mn = lo[0], mx = hi[0];
   for(int k = 1; k < w; k++)
     {
      if(lo[k] < mn) { mn = lo[k]; p = k; }   // `<` estricto: gana la mas vieja
      if(hi[k] > mx) mx = hi[k];
     }
   min_tramo = mn;
   max_tramo = mx;

   int offset = (w - 1) - p;
   double vol_min = (double)iTickVolume(_Symbol, _Period, desp + offset);
   double vol_act = (double)iTickVolume(_Symbol, _Period, desp);

   //--- climax: el volumen de la barra del minimo supera el cuantil movil.
   double vol_umbral = 0.0;
   if(!CuantilVolumen(desp, InpPctVol, vol_umbral))
      return(false);
   if(!(vol_min > vol_umbral))
      return(false);

   if(!(iLow(_Symbol, _Period, desp) >= mn))
      return(false);
   if(!(vol_act < vol_min))
      return(false);

   //--- regimen_ok: el ATR relativo actual por debajo de su cuantil movil.
   if(!AtrEn(desp, atr_i))
      return(false);
   double pct = 0.0;
   if(!CuantilRegimen(desp, InpPctVolRegimen, pct))
      return(false);
   return((atr_i / cierre) < pct);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   double cierre = iClose(_Symbol, _Period, desp);
   if(cierre <= 0.0)
      return;

   double mn = TESIS_VACIO, mx = TESIS_VACIO, atr = TESIS_VACIO;
   entrada = Disparo(desp, mn, mx, atr);   // serie CRUDA, ver la cabecera

   if(g_en_pos)
     {
      g_barras++;
      bool sale = false;
      if(!EsVacio(g_max_ent) && cierre > g_max_ent)
         sale = true;
      if(!sale && !EsVacio(g_min_ent) && !EsVacio(g_atr_ent))
        {
         double stop = g_min_ent - STOP_ATR * g_atr_ent;
         if(cierre < stop)
            sale = true;
        }
      if(!sale && g_barras >= InpHoldMax)
         sale = true;
      if(sale)
        {
         salida    = true;
         g_en_pos  = false;
         g_barras  = 0;
         g_min_ent = TESIS_VACIO;
         g_max_ent = TESIS_VACIO;
         g_atr_ent = TESIS_VACIO;
        }
     }
   else
     {
      if(entrada)
        {
         g_en_pos  = true;
         g_barras  = 0;
         g_min_ent = mn;
         g_max_ent = mx;
         g_atr_ent = atr;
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
   Print("REVE_1833ce8f: calentamiento sobre ", repasadas, " barras previas (dentro=",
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

   //--- Conflicto: 3 barras segun el .md. El motor ignora las dos. Ver cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
