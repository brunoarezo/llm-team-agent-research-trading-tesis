//+------------------------------------------------------------------+
//| CALE_sp500_4h_ff56794d.mq5                                       |
//| Patron de dia de la semana en sp500 4h: compra la barra numero   |
//| hora_entrada del dia_entrada y suelta la barra del mismo indice  |
//| del dia_salida. No mira ningun precio.                           |
//|                                                                  |
//| hora_entrada ES UN INDICE DE BARRA, NO UNA HORA                  |
//|   El fuente lo compara contra el cumcount de la barra dentro de  |
//|   su dia natural (index.normalize()), no contra index.hour. En   |
//|   esta serie hay dias con cinco, cuatro o tres barras, asi que   |
//|   hora_entrada = 2 no siempre cae en las 08:00: el port cuenta   |
//|   barras hacia atras hasta cambiar de dia.                       |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES UN if/elif, NO DOS SENALES CRUDAS       |
//|   El fuente entra solo en plano y sale solo con posicion, y con  |
//|   dia_entrada = 0 y dia_salida = 1 ninguna barra puede ser las   |
//|   dos cosas. Se replica tal cual: 423 entradas y 422 salidas     |
//|   para 423 operaciones, la ultima abierta al cortar el periodo.  |
//|                                                                  |
//| EL ESTADO SE CALIENTA                                            |
//|   en_posicion es estado propio y el tester adelanta el arranque  |
//|   sin disparar OnTick: Calentar() repasa esa historia acotada a  |
//|   InpDesde y sin operar.                                         |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDiaEntrada  = 0;   // dia_entrada (0 = lunes, como pandas)
input int      InpDiaSalida   = 1;   // dia_salida
input int      InpHoraEntrada = 2;   // hora_entrada (indice de barra en el dia)
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define TOPE_DIA 48

CTesisArnes arnes;

bool g_en_pos   = false;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Barras del mismo dia natural que preceden a `desp` (el cumcount).
int PosicionEnDia(const int desp, const datetime t)
  {
   long dia = (long)t / 86400;
   int cuenta = 0;
   for(int j = desp + 1; j <= desp + TOPE_DIA; j++)
     {
      datetime tj = iTime(_Symbol, _Period, j);
      if(tj == 0) break;
      if((long)tj / 86400 != dia) break;
      cuenta++;
     }
   return(cuenta);
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0) return(false);

   MqlDateTime st;
   TimeToStruct(t, st);
   int dow = (st.day_of_week + 6) % 7;         // domingo=0 (MQL) -> lunes=0 (pandas)
   int idx = PosicionEnDia(desp, t);

   bool es_hora = (idx == InpHoraEntrada);
   bool er = es_hora && (dow == InpDiaEntrada);
   bool xr = es_hora && (dow == InpDiaSalida);

   if(!g_en_pos && er)
     {
      entrada  = true;
      g_en_pos = true;
     }
   else
      if(g_en_pos && xr)
        {
         salida   = true;
         g_en_pos = false;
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
   Print("CALE_ff56794d: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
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
