//+------------------------------------------------------------------+
//| TREN_gbpusd_4h_8d5f7106.mq5                                      |
//| Compra del retroceso en tendencia alcista sostenida del gbpusd:  |
//| entra cuando la media larga sube respecto a hace                 |
//| lookback_tendencia barras y el cierre perfora la banda inferior  |
//| de la media corta, y sale al recuperar esa media o por plazo.    |
//|                                                                  |
//| LA BANDA MEZCLA PRECIO Y RETORNOS                                |
//|   `media_corta - k_desv * desv_retornos * media_corta`: la       |
//|   desviacion es la de los RETORNOS (pct_change), adimensional, y |
//|   se convierte en precio multiplicando por la media corta. No es |
//|   una banda de Bollinger sobre el precio; usar la desviacion del |
//|   cierre daria una banda cientos de veces mas ancha.             |
//|   `rolling(ma_corto).std()` es muestral (ddof = 1) y necesita    |
//|   ma_corto retornos completos, es decir ma_corto + 1 cierres.    |
//|                                                                  |
//| LA TENDENCIA COMPARA LA MEDIA LARGA CONSIGO MISMA                |
//|   `media_larga - media_larga.shift(lookback_tendencia) > 0`:     |
//|   hacen falta ma_largo + lookback_tendencia cierres antes de que |
//|   exista la primera senal.                                       |
//|                                                                  |
//| LA SALIDA SOLO SE MIRA ESTANDO DENTRO, Y NUNCA EN LA BARRA DE    |
//| ENTRADA                                                          |
//|   El bucle del fuente es if/else: en la barra que entra no se    |
//|   evalua la salida, y `barras_en_posicion` empieza a contar en   |
//|   la barra siguiente, asi que el plazo hold_max se agota         |
//|   hold_max barras despues de la entrada. De ahi los 0            |
//|   conflictos del `.md`.                                          |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras y no dispara        |
//|   OnTick sobre ellas. Calentar() repasa por EvaluarBarra las     |
//|   barras cerradas de [InpDesde, barra 1) sin operar, para que    |
//|   la maquina de estados llegue viva al primer tick. Se acota a   |
//|   InpDesde porque en la etapa 2 el broker tiene mas historia.    |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaLargo            = 174;                  // ma_largo
input int      InpMaCorto            = 11;                   // ma_corto
input double   InpKDesv              = 2.6959180025734444;   // k_desv
input int      InpLookbackTendencia  = 22;                   // lookback_tendencia
input int      InpHoldMax            = 29;                   // hold_max
input string   InpSalida             = "trades_mt5.csv";
input datetime InpDesde              = D'2018.01.01';
input datetime InpHasta              = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Senales crudas de la barra cerrada `desp`, antes de la maquina de
//--- estados. Devuelve falso si falta historia (NaN de pandas).
bool Crudas(const int desp, bool &entrada_raw, bool &salida_raw)
  {
   entrada_raw = false;
   salida_raw  = false;

   int total = InpMaLargo + InpLookbackTendencia;
   if(InpMaCorto + 1 > total)
      total = InpMaCorto + 1;

   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total)
      return(false);

   int idx = total - 1;                    // la barra que decide
   double cierre = c[idx];
   if(cierre <= 0.0)
      return(false);

   double suma = 0.0;
   for(int i = idx - InpMaLargo + 1; i <= idx; i++)
      suma += c[i];
   double media_larga = suma / InpMaLargo;

   int fin_pasada = idx - InpLookbackTendencia;
   suma = 0.0;
   for(int i = fin_pasada - InpMaLargo + 1; i <= fin_pasada; i++)
      suma += c[i];
   double media_larga_pasada = suma / InpMaLargo;

   suma = 0.0;
   for(int i = idx - InpMaCorto + 1; i <= idx; i++)
      suma += c[i];
   double media_corta = suma / InpMaCorto;

   //--- Desviacion muestral de los ma_corto retornos que terminan aqui.
   double sumr = 0.0;
   for(int i = idx - InpMaCorto + 1; i <= idx; i++)
     {
      if(c[i - 1] <= 0.0)
         return(false);
      sumr += c[i] / c[i - 1] - 1.0;
     }
   double media_r = sumr / InpMaCorto;
   double acum = 0.0;
   for(int i = idx - InpMaCorto + 1; i <= idx; i++)
     {
      double d = (c[i] / c[i - 1] - 1.0) - media_r;
      acum += d * d;
     }
   double desv = MathSqrt(acum / (InpMaCorto - 1));

   double banda_inferior = media_corta - InpKDesv * desv * media_corta;

   entrada_raw = (media_larga - media_larga_pasada) > 0.0 && cierre < banda_inferior;
   salida_raw  = cierre > media_corta;
   return(true);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   bool entrada_raw = false, salida_raw = false;
   //--- Sin historia suficiente, pandas tiene NaN: las dos crudas son falsas,
   //--- pero el contador de barras dentro sigue corriendo igual.
   Crudas(desp, entrada_raw, salida_raw);

   if(!g_en_pos)
     {
      if(entrada_raw)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if(salida_raw || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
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
   Print("TREN_8d5f7106: calentamiento sobre ", repasadas, " barras previas (dentro=",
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
