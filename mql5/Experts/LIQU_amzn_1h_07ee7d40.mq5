//+------------------------------------------------------------------+
//| LIQU_amzn_1h_07ee7d40.mq5                                        |
//| Prima de inmediatez al hueco de apertura en AMZN: compra la      |
//| primera barra del dia cuando abrio con un hueco bajista mayor    |
//| que gap_k ATR diarios y la barra cerro alcista (hueco absorbido).|
//| Sale al cerrar el hueco, en la ultima barra estimada del dia o   |
//| a las hold_bars barras.                                          |
//|                                                                  |
//| EL DIA ES LA FECHA NATURAL DE LA MARCA DE TIEMPO                 |
//|   `index.date`, y "el dia anterior" es el dia de datos anterior  |
//|   (fines de semana y feriados no existen). Diarios: maximo,      |
//|   minimo, ultimo cierre y primera apertura de las barras del dia.|
//|   ATR diario = media SIMPLE de atr_n TR diarios de los dias      |
//|   ESTRICTAMENTE anteriores (`daily_atr.shift(1)`); el TR del     |
//|   primer dia de la historia vale H-L.                            |
//|                                                                  |
//| LA ULTIMA BARRA SE ESTIMA CON EL DIA ANTERIOR                    |
//|   `bar_pos >= barras_del_dia_anterior - 1`. En un dia corto      |
//|   (medio feriado: 4 a 6 barras contra 7) la salida no llega a    |
//|   esa barra y sigue al dia siguiente, donde el hueco cerrado se  |
//|   mide contra el cierre del dia corto. Se replica tal cual.      |
//|                                                                  |
//| NO HAY MAQUINA DE ESTADOS EN EL FUENTE                           |
//|   `entries` es la mascara cruda y CADA entrada cruda agenda su   |
//|   propia salida (busqueda hacia adelante de 1 a hold_bars        |
//|   barras), aunque el motor la ignore por estar ya en posicion.   |
//|   `exits` es la union. El port lleva una lista de salidas        |
//|   pendientes con su edad, como LIQU_btcusd_1h_7640dcfc.          |
//|   0 conflictos entrada/salida medidos en Python; la guarda queda.|
//|                                                                  |
//| Estado propio (salidas pendientes): Calentar() desde InpDesde.   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input double   InpGapK     = 0.30780915951731624;   // gap_k
input int      InpAtrN     = 15;                    // atr_n
input int      InpHoldBars = 6;                     // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_PENDIENTES 64
#define TOPE_BLOQUE    100000

CTesisArnes arnes;

int  g_edad[MAX_PENDIENTES];
int  g_np = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

datetime Dia(const datetime t) { return(t - (t % 86400)); }

void Empujar(void)
  {
   if(g_np < MAX_PENDIENTES) { g_edad[g_np] = 0; g_np++; }
   else Print("LIQU_07ee7d40: lista de salidas pendientes llena");
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_np - 1; j++) g_edad[j] = g_edad[j + 1];
   g_np--;
  }

//--- Bloque de hasta `k` barras que termina en `desp`, en orden ASCENDENTE
//--- (sin ArraySetAsSeries: [0] la mas vieja, [n-1] la barra `desp`;
//--- decisions/0165). `principio` dice si el bloque llega a la primera
//--- barra de la historia.
int Bloque(const int desp, const int k, datetime &t[], double &o[], double &h[],
           double &l[], double &c[], bool &principio)
  {
   int total = Bars(_Symbol, _Period);
   int n = MathMin(k, total - desp);
   if(n <= 0) return(0);
   principio = (n == total - desp);
   if(CopyTime(_Symbol,  _Period, desp, n, t) != n) return(0);
   if(CopyOpen(_Symbol,  _Period, desp, n, o) != n) return(0);
   if(CopyHigh(_Symbol,  _Period, desp, n, h) != n) return(0);
   if(CopyLow(_Symbol,   _Period, desp, n, l) != n) return(0);
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(0);
   return(n);
  }

//+------------------------------------------------------------------+
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t[]; double o[], h[], l[], c[];
   bool principio = false;
   int n = 0;
   int ini[], fin[];
   int nd = 0;
   int quiero = InpAtrN + 2;   // hoy + atr_n dias para el ATR + el cierre previo del mas viejo

   //--- Dias de datos del bloque, del mas nuevo (0 = hoy) al mas viejo. Un
   //--- dia que empieza en el indice 0 puede estar cortado: si el bloque
   //--- no llega al principio de la historia, se agranda.
   for(int k = 24 * (InpAtrN + 4); k <= 2 * TOPE_BLOQUE; k *= 2)
     {
      n = Bloque(desp, k, t, o, h, l, c, principio);
      if(n <= 0) return(false);
      nd = 0;
      int z = n - 1;
      while(z >= 0 && nd < quiero)
        {
         int a = z;
         while(a > 0 && Dia(t[a - 1]) == Dia(t[z])) a--;
         ArrayResize(ini, nd + 1);
         ArrayResize(fin, nd + 1);
         ini[nd] = a; fin[nd] = z; nd++;
         z = a - 1;
        }
      if(ini[nd - 1] > 0 || principio)
         break;
      if(k >= TOPE_BLOQUE) { nd--; break; }   // no deberia pasar: se descarta el dia cortado
     }
   if(nd < 1) return(false);

   int j = n - 1;                    // la barra que decide
   int pos = j - ini[0];             // posicion dentro de su dia
   bool hay_previo = (nd >= 2);
   double prev_close = hay_previo ? c[fin[1]] : 0.0;
   int    nprev      = hay_previo ? fin[1] - ini[1] + 1 : 0;

   //--- Salidas pendientes primero: cada entrada busca su salida desde la
   //--- barra siguiente (offset 1), nunca en su propia barra.
   for(int k = g_np - 1; k >= 0; k--)
     {
      g_edad[k]++;
      bool hueco_cerrado = hay_previo && (c[j] > prev_close);
      bool ultima_barra  = hay_previo && (pos >= nprev - 1);
      if(hueco_cerrado || ultima_barra || g_edad[k] >= InpHoldBars)
        {
         salida = true;
         Quitar(k);
        }
     }

   //--- Entrada: solo en la primera barra del dia, con atr_n dias previos.
   if(pos == 0 && hay_previo && nd - 1 >= InpAtrN)
     {
      double suma = 0.0;
      for(int d = 1; d <= InpAtrN; d++)
        {
         double H = h[ini[d]], L = l[ini[d]];
         for(int m = ini[d] + 1; m <= fin[d]; m++)
           {
            if(h[m] > H) H = h[m];
            if(l[m] < L) L = l[m];
           }
         double tr = H - L;
         if(d + 1 < nd)
           {
            double pc = c[fin[d + 1]];
            tr = MathMax(tr, MathMax(MathAbs(H - pc), MathAbs(L - pc)));
           }
         //--- sin dia anterior en el bloque: es el primer dia de la
         //--- historia (principio) y su TR es H-L, como en pandas.
         suma += tr;
        }
      double atr = suma / InpAtrN;
      double gap = o[j] - prev_close;
      if(atr > 0.0 && gap < -(InpGapK * atr) && c[j] > o[j])
        {
         entrada = true;
         Empujar();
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
   Print("LIQU_07ee7d40: calentamiento sobre ", repasadas, " barras previas (",
         g_np, " salidas pendientes)");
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

   //--- Conflicto: 0 barras medidas en Python. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
