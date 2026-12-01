//+------------------------------------------------------------------+
//| OVER_xauusd_1h_1cc695fb.mq5                                      |
//| Prima overnight del oro: compra a hora_entrada cuando el rango   |
//| agregado reciente esta por debajo de su mediana y el precio va   |
//| por encima de su media, y suelta a hora_salida o al tope fijo.   |
//|                                                                  |
//| LA MEDIANA ES DE RANGOS AGREGADOS, NO DE BARRAS                  |
//|   `tr.rolling(barras_rango).sum()` primero y sobre ESA serie     |
//|   `rolling(ventana_norma).median()`. Las dos ventanas incluyen   |
//|   la barra que decide y llevan min_periods igual a la ventana,   |
//|   asi que hacen falta barras_rango + ventana_norma barras de     |
//|   historia; con menos, no hay senal.                             |
//|                                                                  |
//| LA MAQUINA DE ESTADOS TIENE `continue`: NUNCA COINCIDEN          |
//|   El bucle del fuente sale y salta a la barra siguiente sin      |
//|   mirar la entrada, de ahi los 0 conflictos del `.md`. El tope   |
//|   HOLD_MAX_BARRAS = 48 esta fijo en el fuente, no es parametro.  |
//|   `barras_transcurridas = i - idx_entrada`: la primera salida    |
//|   posible es la barra siguiente a la entrada, no la misma.       |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras para tener datos y  |
//|   NO dispara OnTick sobre ellas. Este port lleva estado (dentro  |
//|   o fuera, y cuantas barras lleva dentro), asi que en la primera |
//|   barra Calentar() repasa por EvaluarBarra las barras cerradas   |
//|   de [InpDesde, barra 1) sin operar. Se acota a InpDesde porque  |
//|   en la etapa 2 el broker tiene historia anterior al parquet.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpBarrasRango  = 5;                    // barras_rango
input int      InpVentanaNorma = 24;                   // ventana_norma
input double   InpFactorRango  = 1.3654180168255858;   // factor_rango
input int      InpHoraEntrada  = 20;                   // hora_entrada
input int      InpHoraSalida   = 7;                    // hora_salida
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

//--- Proteccion fija del fuente, no es un parametro libre.
#define HOLD_MAX_BARRAS 48

CTesisArnes arnes;

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

double Mediana(double &v[], const int n)
  {
   ArraySort(v);
   if(n % 2 == 1)
      return(v[n / 2]);
   return(0.5 * (v[n / 2 - 1] + v[n / 2]));
  }

//--- Condicion de entrada candidata (antes de la maquina de estados).
bool Candidata(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t <= 0)
      return(false);
   MqlDateTime s;
   TimeToStruct(t, s);
   if(s.hour != InpHoraEntrada)
      return(false);

   int total = InpBarrasRango + InpVentanaNorma;   // 1 barra extra para el cierre previo
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);

   //--- indice 0 = barra mas vieja; total-1 = la barra `desp` que decide.
   double tr[];
   ArrayResize(tr, total);
   tr[0] = 0.0;
   for(int j = 1; j < total; j++)
     {
      double previo = c[j - 1];
      tr[j] = MathMax(h[j] - l[j],
                      MathMax(MathAbs(h[j] - previo), MathAbs(l[j] - previo)));
     }

   //--- rango agregado de las ultimas barras_rango barras, para cada j util.
   double agg[];
   ArrayResize(agg, InpVentanaNorma);
   int primero = InpBarrasRango;                   // primer j con agregado valido
   for(int k = 0; k < InpVentanaNorma; k++)
     {
      int j = primero + k;
      double suma = 0.0;
      for(int m = j - InpBarrasRango + 1; m <= j; m++)
         suma += tr[m];
      agg[k] = suma;
     }

   double rango_agregado = agg[InpVentanaNorma - 1];   // el de la barra que decide
   double copia[];
   ArrayResize(copia, InpVentanaNorma);
   for(int k = 0; k < InpVentanaNorma; k++)
      copia[k] = agg[k];
   double mediana = Mediana(copia, InpVentanaNorma);

   double suma_c = 0.0;
   for(int k = total - InpVentanaNorma; k < total; k++)
      suma_c += c[k];
   double sma = suma_c / InpVentanaNorma;

   bool filtro_rango     = rango_agregado < InpFactorRango * mediana;
   bool filtro_tendencia = c[total - 1] > sma;
   return(filtro_rango && filtro_tendencia);
  }

//--- Una barra cerrada del bucle del fuente: avanza el estado y devuelve
//--- sus senales. Misma funcion para el calentamiento y para OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   datetime t = iTime(_Symbol, _Period, desp);
   if(t <= 0)
      return;
   MqlDateTime s;
   TimeToStruct(t, s);

   if(g_en_pos)
     {
      g_barras++;                       // i - idx_entrada
      if(s.hour == InpHoraSalida || g_barras >= HOLD_MAX_BARRAS)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
         return;                        // el `continue` del fuente
        }
     }

   if(!g_en_pos && Candidata(desp))
     {
      entrada  = true;
      g_en_pos = true;
      g_barras = 0;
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
   Print("OVER_1cc695fb: calentamiento sobre ", repasadas, " barras previas");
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
