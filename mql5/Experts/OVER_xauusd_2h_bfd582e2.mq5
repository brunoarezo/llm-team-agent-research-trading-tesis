//+------------------------------------------------------------------+
//| OVER_xauusd_2h_bfd582e2.mq5                                      |
//| Prima overnight del oro en 2h: compra en la primera barra del    |
//| dia a partir de hora_entrada si esa barra no viene dislocada, y  |
//| suelta en la primera barra del dia a partir de hora_salida o al  |
//| agotarse el plazo desde la ultima SENAL de entrada.              |
//|                                                                  |
//| LAS VENTANAS SON "PRIMERA BARRA DEL DIA A PARTIR DE LA HORA"     |
//|   `(hour >= h) & ((prev_hour < h) | (day != prev_day))`: no es   |
//|   una hora exacta sino el flanco de entrada en la franja, o la   |
//|   primera barra de un dia natural nuevo que ya este dentro de    |
//|   ella (lo que pasa tras un hueco de fin de semana). La hora     |
//|   previa es la de la barra ANTERIOR DE LA SERIE, no la de hace   |
//|   dos horas de reloj.                                            |
//|                                                                  |
//| EL PLAZO CUENTA DESDE LA ULTIMA SENAL, NO DESDE LA POSICION      |
//|   `entry_idx = where(entries, i, nan).ffill()`: se reinicia con  |
//|   cada senal de entrada, haya abierto o no, y `>= hold_max`      |
//|   sigue en verdadero hasta la senal siguiente (de ahi las 4.986  |
//|   salidas frente a 1.750 entradas).                              |
//|                                                                  |
//| PORT SIN ESTADO: SE MIRA HACIA ATRAS EN VEZ DE ACUMULAR          |
//|   La senal de entrada es funcion pura de la barra, asi que las   |
//|   barras desde la ultima senal se recuperan reevaluandola hacia  |
//|   atras sobre un bloque de historia. Asi no hace falta Calentar()|
//|   y el arranque desplazado del tester no puede vaciar nada. Si   |
//|   en todo el bloque no hubo ninguna senal se toma como el NaN    |
//|   de `entry_idx` (sin plazo que agotar).                         |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE E INCLUYE LA BARRA ACTUAL. |
//| ATR sin historia o igual a cero deja el ratio en NaN y la        |
//| entrada apagada (`replace(0, np.nan)`).                          |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraEntrada = 17;                  // hora_entrada
input int      InpHoraSalida  = 10;                  // hora_salida
input double   InpRangoMax    = 1.5899916399030551;  // rango_max
input int      InpAtrN        = 11;                  // atr_n
input int      InpHoldMax     = 13;                  // hold_max
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

//--- Cuantas barras hacia atras se rehace la senal de entrada para
//--- reconstruir el ffill de entry_idx. Con ventana de entrada diaria
//--- sobra de largo; si aun asi no hay ninguna, se trata como NaN.
#define LARGO_SCAN 400

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool VentanaDiaria(const MqlRates &r[], const int j, const int hora)
  {
   if(j < 1)
      return(false);
   MqlDateTime a, b;
   TimeToStruct(r[j].time,     a);
   TimeToStruct(r[j - 1].time, b);
   if(a.hour < hora)
      return(false);
   bool dia_nuevo = ((long)r[j].time / 86400) != ((long)r[j - 1].time / 86400);
   return(b.hour < hora || dia_nuevo);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   int pedidas = LARGO_SCAN + InpAtrN + 1;
   MqlRates r[];
   int n = CopyRates(_Symbol, _Period, 1, pedidas, r);
   if(n < InpAtrN + 2)
      return;
   //--- La copia tiene que terminar en la ultima barra cerrada.
   if(r[n - 1].time != iTime(_Symbol, _Period, 1))
      return;

   double tr[];
   ArrayResize(tr, n);
   tr[0] = 0.0;
   for(int j = 1; j < n; j++)
     {
      double previo = r[j - 1].close;
      tr[j] = MathMax(r[j].high - r[j].low,
                      MathMax(MathAbs(r[j].high - previo), MathAbs(r[j].low - previo)));
     }

   //--- Senal de entrada CRUDA en cada barra del bloque.
   bool entrada_en[];
   ArrayResize(entrada_en, n);
   for(int j = 0; j < n; j++)
     {
      entrada_en[j] = false;
      if(j < InpAtrN)                       // min_periods del ATR (TR desde j=1)
         continue;
      if(!VentanaDiaria(r, j, InpHoraEntrada))
         continue;
      double suma = 0.0;
      for(int m = j - InpAtrN + 1; m <= j; m++)
         suma += tr[m];
      double atr = suma / InpAtrN;
      if(atr <= 0.0)                        // replace(0, nan)
         continue;
      double ratio = (r[j].high - r[j].low) / atr;
      entrada_en[j] = (ratio < InpRangoMax);
     }

   bool entrada = entrada_en[n - 1];

   //--- Barras desde la ultima senal de entrada (el ffill de entry_idx).
   bool por_plazo = false;
   for(int k = 0; k < n; k++)
     {
      int j = n - 1 - k;
      if(j < 0)
         break;
      if(entrada_en[j])
        {
         por_plazo = (k >= InpHoldMax);
         break;
        }
     }

   bool salida = VentanaDiaria(r, n - 1, InpHoraSalida) || por_plazo;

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
