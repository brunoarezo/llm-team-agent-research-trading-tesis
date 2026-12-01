//+------------------------------------------------------------------+
//| OVER_xauusd_1h_bccb2d73.mq5                                      |
//| Prima de cierre americano en el oro: compra a hora_cierre si el  |
//| precio va por encima de su media larga y no viene extendido, y   |
//| suelta en la primera barra de hora_salida posterior.             |
//|                                                                  |
//| CADA ENTRADA AGENDA SU PROPIA SALIDA: HAY QUE LLEVAR UNA COLA    |
//|   El fuente recorre TODAS las entradas -tambien las que el motor |
//|   descarta por estar ya dentro- y para cada una busca la primera |
//|   barra de hora_salida en (pos, pos + 30]; si no la encuentra,   |
//|   marca la barra pos + 30. Varias entradas pueden resolverse en  |
//|   la misma barra (por eso 1.109 entradas dan 910 operaciones).   |
//|   El port guarda la edad de cada entrada pendiente y emite       |
//|   salida cuando alguna se resuelve. MAX_BARRAS = 30 es fijo.     |
//|                                                                  |
//| EL ORDEN DENTRO DE LA BARRA ES SALIDA Y DESPUES ENTRADA          |
//|   La busqueda empieza en pos + 1, asi que una entrada nunca      |
//|   puede resolverse en su propia barra: primero se envejece la    |
//|   cola y se resuelve, y solo despues se agenda la de hoy.        |
//|                                                                  |
//| EL RETORNO ES pct_change(ultimas_n), NO UN RETORNO POR BARRA     |
//|   `close[i] / close[i - ultimas_n] - 1`, en porcentaje y en      |
//|   valor absoluto contra umbral_ext, con `<=`.                    |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras y no dispara        |
//|   OnTick sobre ellas; la media de 99 barras deja la primera      |
//|   entrada posible justo en ese borde. Calentar() repasa por      |
//|   EvaluarBarra las barras cerradas de [InpDesde, barra 1) sin    |
//|   operar, para que la cola arranque como la de Python. Se acota  |
//|   a InpDesde porque en la etapa 2 el broker tiene mas historia.  |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaN        = 99;                  // ma_n
input int      InpUltimasN   = 3;                   // ultimas_n
input double   InpUmbralExt  = 3.176483561361404;   // umbral_ext
input int      InpHoraCierre = 18;                  // hora_cierre
input int      InpHoraSalida = 0;                   // hora_salida
input string   InpSalida     = "trades_mt5.csv";
input datetime InpDesde      = D'2018.01.01';
input datetime InpHasta      = D'2026.05.09';

//--- Ventana de seguridad fija del fuente, no es un parametro libre.
#define MAX_BARRAS 30
#define TOPE_COLA  (MAX_BARRAS + 2)

CTesisArnes arnes;

int  g_edad[TOPE_COLA];      // barras transcurridas de cada entrada pendiente
int  g_np = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Condicion de entrada CRUDA en la barra cerrada `desp`.
bool SenalEntrada(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t <= 0)
      return(false);
   MqlDateTime s;
   TimeToStruct(t, s);
   if(s.hour != InpHoraCierre)
      return(false);

   int total = InpMaN;
   if(InpUltimasN + 1 > total)
      total = InpUltimasN + 1;

   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total)
      return(false);

   double cierre = c[total - 1];
   if(cierre <= 0.0)
      return(false);

   double suma = 0.0;
   for(int i = total - InpMaN; i < total; i++)
      suma += c[i];
   double ma = suma / InpMaN;

   double previo = c[total - 1 - InpUltimasN];
   if(previo <= 0.0)
      return(false);
   double ret = (cierre / previo - 1.0) * 100.0;

   return(cierre > ma && MathAbs(ret) <= InpUmbralExt);
  }

//--- Una barra del recorrido del fuente: envejece la cola, resuelve las
//--- salidas y agenda la entrada de hoy. Igual en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t <= 0)
      return;
   MqlDateTime s;
   TimeToStruct(t, s);

   int k = 0;
   while(k < g_np)
     {
      g_edad[k]++;
      bool resuelta = (s.hour == InpHoraSalida && g_edad[k] <= MAX_BARRAS)
                      || (g_edad[k] >= MAX_BARRAS);
      if(resuelta)
        {
         salida = true;
         for(int m = k; m < g_np - 1; m++)
            g_edad[m] = g_edad[m + 1];
         g_np--;
        }
      else
         k++;
     }

   entrada = SenalEntrada(desp);
   if(entrada && g_np < TOPE_COLA)
     {
      g_edad[g_np] = 0;
      g_np++;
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
      bool e = false, sal = false;
      EvaluarBarra(desp, e, sal);
      repasadas++;
     }
   Print("OVER_bccb2d73: calentamiento sobre ", repasadas, " barras previas (",
         g_np, " entradas pendientes en la cola)");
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
