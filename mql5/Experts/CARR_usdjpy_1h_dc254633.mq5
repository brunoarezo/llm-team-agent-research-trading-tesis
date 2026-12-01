//+------------------------------------------------------------------+
//| CARR_usdjpy_1h_dc254633.mq5                                      |
//| Carry intradia en el dolar-yen 1h: compra la barra de las 11     |
//| UTC cuando la barra anterior venia por encima de su media de 50  |
//| y con retroceso somero; suelta al perder la media o a las 10     |
//| barras.                                                          |
//|                                                                  |
//| LA ENTRADA MIRA LA BARRA ANTERIOR, LA SALIDA LA ACTUAL           |
//|   `prev_close > prev_sma` y `prev_retroceso_norm < umbral` estan |
//|   desplazados un `shift(1)`, asi que se evaluan en la barra      |
//|   desp+1; en cambio `tendencia_rota = close < sma` se evalua sin |
//|   desplazar. El port calcula la media en los dos                 |
//|   desplazamientos a partir de una sola copia de 51 cierres.      |
//|                                                                  |
//| EL RETROCESO SE NORMALIZA CON EL ATR DE MEDIA SIMPLE             |
//|   `(high.rolling(27).max() - close) / tr.rolling(27).mean()`,    |
//|   ambos con ventana 27 y ambos incluyendo la barra evaluada.     |
//|   Nunca iATR: seria Wilder. Con ATR cero el cociente es infinito |
//|   o NaN y la condicion `< umbral` es falsa, de ahi que el port   |
//|   descarte ese caso.                                             |
//|                                                                  |
//| LAS ENTRADAS SON CRUDAS Y LAS SALIDAS VAN POR SENAL              |
//|   El fuente no filtra las entradas por estado: recorre           |
//|   `entries.values` y marca una salida por cada candidata. El     |
//|   port lleva una lista de barridos pendientes, uno por senal,    |
//|   que disparan en la primera de las 10 barras siguientes que     |
//|   cierre por debajo de la media, o en la decima.                 |
//|                                                                  |
//| EL ESTADO SE CALIENTA sobre la historia anterior al arranque     |
//|   desplazado del tester, acotada a InpDesde y sin operar.        |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada      = 11;                  // hora_entrada
input int      InpNTendencia       = 50;                  // n_tendencia
input int      InpNRetroceso       = 27;                  // n_retroceso
input double   InpUmbralRetroceso  = 0.5921244628292925;  // umbral_retroceso
input int      InpHoldBars         = 10;                  // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_BARRIDOS 64

CTesisArnes arnes;

int  g_edad[MAX_BARRIDOS];
int  g_nb = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Medias del cierre en `desp` y en `desp+1`, de una sola copia.
bool DosMedias(const int desp, const int n, double &media, double &media_prev)
  {
   int total = n + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double s1 = 0.0, s0 = 0.0;
   for(int k = 1; k <= n; k++)     s1 += c[k];        // termina en desp
   for(int k = 0; k <= n - 1; k++) s0 += c[k];        // termina en desp+1
   media      = s1 / n;
   media_prev = s0 / n;
   return(true);
  }

//--- Retroceso normalizado por el ATR simple, en `desp+1`.
bool RetrocesoNorm(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp + 1, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp + 1, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp + 1, total, c) != total) return(false);

   double suma = 0.0, maximo = h[1];
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
      if(h[k] > maximo) maximo = h[k];
     }
   double atr = suma / n;
   if(atr <= 0.0) return(false);      // cociente infinito o NaN: condicion falsa
   salida = (maximo - c[total - 1]) / atr;
   return(true);
  }

void Empujar(void)
  {
   if(g_nb >= MAX_BARRIDOS) return;
   g_edad[g_nb] = 0;
   g_nb++;
  }

void Quitar(const int k)
  {
   for(int j = k; j < g_nb - 1; j++)
      g_edad[j] = g_edad[j + 1];
   g_nb--;
  }

//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   datetime t  = iTime(_Symbol, _Period, desp);
   double   c1 = iClose(_Symbol, _Period, desp);
   if(t == 0 || c1 <= 0.0) return(false);

   MqlDateTime st;
   TimeToStruct(t, st);

   double sma = 0.0, sma_prev = 0.0;
   bool hay_sma = DosMedias(desp, InpNTendencia, sma, sma_prev);
   bool rota = hay_sma && (c1 < sma);

   //--- Barridos pendientes primero: el fuente recorre j desde pos+1.
   for(int k = g_nb - 1; k >= 0; k--)
     {
      g_edad[k]++;
      if(rota || g_edad[k] >= InpHoldBars)
        {
         salida = true;
         Quitar(k);
        }
     }

   //--- Entrada cruda.
   if(st.hour == InpHoraEntrada && hay_sma)
     {
      double c_prev = iClose(_Symbol, _Period, desp + 1);
      double retro = 0.0;
      bool hay_retro = RetrocesoNorm(desp, InpNRetroceso, retro);
      if(c_prev > 0.0 && c_prev > sma_prev && hay_retro && retro < InpUmbralRetroceso)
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
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("CARR_dc254633: calentamiento sobre ", repasadas, " barras previas (",
         g_nb, " barridos abiertos)");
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
