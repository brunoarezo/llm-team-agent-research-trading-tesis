//+------------------------------------------------------------------+
//| TREN_ndx_1h_11d5764f.mq5                                         |
//| Seguimiento de tendencia del ndx en 1h: compra la ruptura del    |
//| canal alto de cierres con la pendiente de la media a favor, y    |
//| suelta al perder el canal bajo de salida o por plazo.            |
//|                                                                  |
//| LOS DOS CANALES EXCLUYEN LA BARRA QUE DECIDE                     |
//|   `close.shift(1).rolling(canal_n).max()` y la version min con   |
//|   salida_n: el extremo se busca en las barras ANTERIORES. Sin el |
//|   shift, `close > canal_alto` no podria ser nunca verdadero.     |
//|                                                                  |
//| LA PENDIENTE ES LA MEDIA CONTRA SI MISMA pend_n BARRAS ATRAS     |
//|   `ma_pend - ma_pend.shift(pend_n)`: dos medias de pend_n        |
//|   cierres separadas por pend_n barras, es decir ventanas         |
//|   contiguas que no se solapan. Hacen falta 2*pend_n cierres.     |
//|                                                                  |
//| EL FUENTE ANULA LA ENTRADA ESTANDO DENTRO                        |
//|   `if entradas[i]: entradas[i] = False` dentro de la rama de     |
//|   posicion abierta, DESPUES de haber marcado la salida. Asi que  |
//|   en la barra en que se sale nunca queda entrada: 0 conflictos   |
//|   en el `.md` y una entrada menos que salidas no es posible al   |
//|   reves (233 entradas, 232 salidas: la ultima sigue abierta).    |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick. Calentar() repasa por EvaluarBarra las barras de       |
//|   [InpDesde, barra 1) sin operar; se acota a InpDesde porque en  |
//|   la etapa 2 el broker tiene historia anterior al parquet. Sin   |
//|   historia suficiente las dos senales son falsas, pero el        |
//|   contador de barras en posicion sigue corriendo igual que en    |
//|   pandas, donde el NaN se rellena con False y el bucle avanza.   |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpCanalN  = 118;                 // canal_n
input int      InpSalidaN = 42;                  // salida_n
input int      InpPendN   = 19;                  // pend_n
input int      InpHoldMax = 269;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Senales crudas de la barra cerrada `desp`.
void Crudas(const int desp, bool &entrada_raw, bool &ruptura_bajista)
  {
   entrada_raw     = false;
   ruptura_bajista = false;

   if(InpCanalN < 1 || InpSalidaN < 1 || InpPendN < 1)
      return;

   int mayor = (InpCanalN > InpSalidaN) ? InpCanalN : InpSalidaN;
   int total = mayor + 1;
   if(2 * InpPendN > total)
      total = 2 * InpPendN;

   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total)
      return;

   int last = total - 1;
   double cierre = c[last];
   if(cierre <= 0.0)
      return;

   //--- Canales sobre las barras anteriores a la que decide.
   double alto = c[last - InpCanalN];
   for(int k = last - InpCanalN + 1; k <= last - 1; k++)
      if(c[k] > alto) alto = c[k];

   double bajo = c[last - InpSalidaN];
   for(int k = last - InpSalidaN + 1; k <= last - 1; k++)
      if(c[k] < bajo) bajo = c[k];

   //--- Dos medias contiguas de pend_n cierres.
   double s1 = 0.0, s2 = 0.0;
   for(int k = last - InpPendN + 1; k <= last; k++)
      s1 += c[k];
   for(int k = last - 2 * InpPendN + 1; k <= last - InpPendN; k++)
      s2 += c[k];
   double pendiente = (s1 - s2) / InpPendN;

   entrada_raw     = (cierre > alto) && (pendiente > 0.0);
   ruptura_bajista = (cierre < bajo);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   bool entrada_raw = false, ruptura_bajista = false;
   Crudas(desp, entrada_raw, ruptura_bajista);

   if(g_en_pos)
     {
      g_barras++;
      if(ruptura_bajista || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
      //--- `entradas[i] = False`: el fuente la borra estando dentro, tambien
      //--- en la barra en que acaba de salir.
     }
   else
     {
      if(entrada_raw)
        {
         entrada  = true;
         g_en_pos = true;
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
   Print("TREN_11d5764f: calentamiento sobre ", repasadas, " barras previas (dentro=",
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
