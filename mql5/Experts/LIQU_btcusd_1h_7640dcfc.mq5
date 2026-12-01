//+------------------------------------------------------------------+
//| LIQU_btcusd_1h_7640dcfc.mq5                                      |
//| Prima de iliquidez del fin de semana en btcusd: compra del shock |
//| bajista con volumen de tics por debajo de su media, suelta       |
//| EXACTAMENTE hold_bars barras despues de cada senal.               |
//|                                                                  |
//| NO HAY MAQUINA DE ESTADOS "EN POSICION" EN EL FUENTE             |
//|   `entries` es una mascara vectorizada cruda, y `exits` se       |
//|   construye desplazando cada indice de entrada `hold_bars`       |
//|   posiciones hacia adelante: `exit_positions = entry_idx +       |
//|   hold_bars`. No importa si ya habia una posicion abierta: cada  |
//|   senal cruda agenda SU PROPIA salida, pudiendo acumular varias  |
//|   pendientes. El port lleva una lista de barridos pendientes     |
//|   (uno por entrada cruda), que disparan exactamente a las        |
//|   hold_bars barras (no "al menos").                               |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 4 VECES SEGUN EL .md         |
//|   Ocurre cuando una nueva senal cruda coincide con el disparo de |
//|   un barrido pendiente. La guarda de conflicto se aplica sobre   |
//|   las mascaras finales, que es lo que ejecuta el motor.          |
//|                                                                  |
//| down_move_size USA pct_change, NO el retorno log                 |
//|   `(-bar_return) * prev_close` con `bar_return =                 |
//|   close.pct_change(1)`, equivalente a `prev_close - close`.      |
//|                                                                  |
//| ESTADO PROPIO (barridos pendientes): HACE FALTA Calentar().      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpTickN    = 44;                   // tick_n
input double   InpTickMult = 0.8999468064797536;   // tick_mult
input int      InpAtrN     = 6;                    // atr_n
input double   InpKAtr     = 1.00879462392181;     // k_atr
input int      InpHoldBars = 7;                    // hold_bars
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define MAX_BARRIDOS 256

CTesisArnes arnes;

int  g_edad[MAX_BARRIDOS];
int  g_nb = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimpleAt(const int desp, const int n, double &salida)
  {
   int total = n + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, desp, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, desp, total, c) != total) return(false);
   double suma = 0.0;
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      suma += MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }
   salida = suma / n;
   return(true);
  }

//--- Media simple de `n` volumenes de tics terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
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
bool Procesar(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   double c2 = iClose(_Symbol, _Period, desp + 1);
   double h1 = iHigh(_Symbol, _Period, desp);
   double l1 = iLow(_Symbol,  _Period, desp);
   if(c1 <= 0.0 || c2 <= 0.0) return(false);

   //--- barridos pendientes primero (orden del fuente: se evaluan antes
   //--- de que una nueva entrada cruda pueda agendar el suyo).
   for(int k = g_nb - 1; k >= 0; k--)
     {
      g_edad[k]++;
      if(g_edad[k] >= InpHoldBars)
        {
         salida = true;
         Quitar(k);
        }
     }

   double atr;
   bool hay_atr = AtrSimpleAt(desp, InpAtrN, atr);
   double vol_avg;
   bool hay_vol = MediaVolumen(desp, InpTickN, vol_avg);
   long  vol_actual = iTickVolume(_Symbol, _Period, desp);

   double bar_return = c1 / c2 - 1.0;
   double down_move_size = (-bar_return) * c2;

   bool low_activity = hay_vol && ((double)vol_actual < vol_avg * InpTickMult);
   bool down_shock = hay_atr && (bar_return < 0.0) && (down_move_size > atr * InpKAtr);

   bool raw_entry = hay_vol && hay_atr && low_activity && down_shock;
   entrada = raw_entry;
   if(raw_entry)
      Empujar();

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
   Print("LIQU_7640dcfc: calentamiento sobre ", repasadas, " barras previas (",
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
   if(!Procesar(1, entrada, salida))
      return;

   //--- Conflicto: 4 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
