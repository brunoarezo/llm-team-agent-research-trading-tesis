//+------------------------------------------------------------------+
//| TREN_xauusd_4h_292527f4.mq5                                      |
//| Compra del retroceso a la media rapida en tendencia establecida  |
//| del oro; salida por media lenta, trailing de ATR o plazo.        |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 9 VECES                      |
//|   Las entradas devueltas son las CRUDAS (`entries` no pasa por   |
//|   el bucle); las salidas si salen de la maquina de estados. En   |
//|   esas 9 barras el motor NO abre ni cierra, pero el estado del   |
//|   Python si cambia: sale (`continue`) y en la barra siguiente    |
//|   puede volver a "entrar" aunque el motor siga dentro. Por eso   |
//|   la maquina de estados de aqui es INDEPENDIENTE de `Abierto()`. |
//|                                                                  |
//| EL RETROCESO SE MIRA EN LAS dip_bars BARRAS PREVIAS              |
//|   `below_fast.rolling(dip_bars).max().shift(1)`: alguna de las   |
//|   barras 2..1+dip_bars cerro por debajo de la media rapida. La   |
//|   barra 1 no cuenta (es la que confirma la reentrada).           |
//|   El NaN inicial de ese rolling se vuelve True con astype(bool), |
//|   pero cae dentro del calentamiento de slow_ma=58 y no importa.  |
//|                                                                  |
//| EL ATR ES DE 14 FIJO, media simple, no es parametro.             |
//|                                                                  |
//| EL MAXIMO SE ACTUALIZA ANTES DE COMPROBAR EL TRAILING            |
//|   `running_max = max(running_max, close)` y despues              |
//|   `close < running_max - stop_atr * atr`. El plazo compara       |
//|   `(i - entry_idx) >= hold_max`.                                 |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpFastMa  = 25;                  // fast_ma
input int      InpSlowMa  = 58;                  // slow_ma
input int      InpDipBars = 7;                   // dip_bars
input double   InpStopAtr = 3.6872043122651097;  // stop_atr
input int      InpHoldMax = 37;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define ATR_N 14

CTesisArnes arnes;

bool   dentro = false;
int    barras = 0;
double maximo = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- True Range de `n` barras terminando en `desp`, en orden cronologico.
//--- La primera barra de la serie no tiene cierre previo y vale H-L, como
//--- en pandas (max ignora el NaN).
bool SerieTR(const int desp, const int n, double &tr[])
  {
   int total = Bars(_Symbol, _Period);
   if(n <= 0 || desp + n > total) return(false);
   bool hay_previo = (desp + n < total);
   int cnt = hay_previo ? n + 1 : n;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desp, cnt, h) != cnt) return(false);
   if(CopyLow(_Symbol,   _Period, desp, cnt, l) != cnt) return(false);
   if(CopyClose(_Symbol, _Period, desp, cnt, c) != cnt) return(false);
   ArrayResize(tr, n);
   int off = hay_previo ? 1 : 0;
   for(int k = 0; k < n; k++)
     {
      int j = k + off;
      double rango = h[j] - l[j];
      if(j == 0) { tr[k] = rango; continue; }
      double p = c[j - 1];
      tr[k] = MathMax(rango, MathMax(MathAbs(h[j] - p), MathAbs(l[j] - p)));
     }
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrMediaSimple(const int desp, const int n, double &salida)
  {
   double tr[];
   if(!SerieTR(desp, n, tr)) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += tr[k];
   salida = s / n;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double rapida = 0.0, lenta = 0.0, atr = 0.0;
   bool hay_rapida = Media(1, InpFastMa, rapida);
   bool hay_lenta  = Media(1, InpSlowMa, lenta);
   bool hay_atr    = AtrMediaSimple(1, ATR_N, atr);

   //--- Alguna de las barras 2..1+dip_bars cerro por debajo de su media
   //--- rapida. Sin media (calentamiento) la barra cuenta como False.
   bool retrocedio = false;
   for(int k = 2; k <= 1 + InpDipBars; k++)
     {
      double f = 0.0;
      double ck = iClose(_Symbol, _Period, k);
      if(ck > 0.0 && Media(k, InpFastMa, f) && ck < f)
        { retrocedio = true; break; }
     }

   //--- Entrada CRUDA, tal como la devuelve generate_signals.
   bool entrada = hay_rapida && hay_lenta
                  && c1 > rapida
                  && retrocedio
                  && rapida > lenta
                  && c1 > lenta;

   bool salida_tendencia = hay_lenta && (c1 < lenta);

   //--- Maquina de estados del Python, independiente del arnes.
   bool salida = false;
   if(dentro)
     {
      if(c1 > maximo) maximo = c1;
      barras++;
      bool trailing = hay_atr && (c1 < maximo - InpStopAtr * atr);
      bool plazo    = (barras >= InpHoldMax);
      if(salida_tendencia || trailing || plazo)
        { salida = true; dentro = false; barras = 0; maximo = 0.0; }
      //--- `continue`: tras salir no se reentra en la misma barra.
     }
   else if(entrada)
     { dentro = true; barras = 0; maximo = c1; }

   //--- Conflicto: 9 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
