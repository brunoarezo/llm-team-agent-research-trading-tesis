//+------------------------------------------------------------------+
//| OVER_xauusd_2h_ec736298.mq5                                      |
//| Prima overnight del oro cobrada solo tras un cierre americano    |
//| debil, con filtro de tendencia alcista de medio plazo, stop en   |
//| ATR y salida por tiempo.                                         |
//|                                                                  |
//| LAS HORAS SE ALINEAN AL RETICULADO DE 2H                         |
//|   `_hour_grid(h) = (h // 2 * 2) % 24`: hora_apertura_europea=7   |
//|   se convierte en 6, y hora_cierre=22 queda en 22. Sin esa       |
//|   alineacion la barra de las 7 no existe y nunca habria ancla.   |
//|                                                                  |
//| EL ANCLA NO SE REINICIA POR DIA                                  |
//|   `close.where(hour == open_hour).ffill()`: el ultimo cierre     |
//|   visto en una barra de las 6, arrastrado sin limite. En la      |
//|   propia barra de las 6 el retorno de sesion vale 0.             |
//|                                                                  |
//| LAS ENTRADAS SON LAS DE LA MAQUINA DE ESTADOS                    |
//|   El bucle solo marca `entries[i]` cuando NO esta en posicion, y |
//|   con `else` la barra que sale no vuelve a entrar. Ademas exige  |
//|   ATR no NaN en la entrada, y congela precio y ATR de entrada    |
//|   para el stop: `close < entry_price - stop_atr * entry_atr`.    |
//|   El plazo se cuenta ANTES de comprobarlo: la barra siguiente a  |
//|   la entrada vale 1.                                             |
//|                                                                  |
//| EL ATR ES DE 14 BARRAS FIJAS, MEDIA SIMPLE, no parametro.        |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraCierre          = 22;                 // hora_cierre
input int      InpHoraAperturaEuropea = 7;                  // hora_apertura_europea
input int      InpMaLargo             = 157;                // ma_largo
input double   InpStopAtr             = 2.188659253199295;  // stop_atr
input int      InpNBarrasSalida       = 13;                 // n_barras_salida
input string   InpSalida              = "trades_mt5.csv";
input datetime InpDesde               = D'2018.01.01';
input datetime InpHasta               = D'2026.05.09';

#define ATR_N 14

CTesisArnes arnes;

int g_hora_cierre   = 0;
int g_hora_apertura = 0;

double g_ancla     = 0.0;
bool   g_hay_ancla = false;

bool   dentro       = false;
int    barras       = 0;
double precio_entr  = 0.0;
double atr_entr     = 0.0;

int HoraReticulada(const int h) { return((h / 2 * 2) % 24); }

int OnInit()
  {
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   g_hora_cierre   = HoraReticulada(InpHoraCierre);
   g_hora_apertura = HoraReticulada(InpHoraAperturaEuropea);
   return(INIT_SUCCEEDED);
  }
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

//--- ATR de media SIMPLE terminando en `desp`.
bool AtrSimple(const int desp, const int n, double &salida)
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre <= 0.0)
      return;

   MqlDateTime t;
   TimeToStruct(iTime(_Symbol, _Period, 1), t);

   //--- El ancla se toma en la propia barra de apertura y se arrastra.
   if(t.hour == g_hora_apertura)
     { g_ancla = cierre; g_hay_ancla = true; }

   double sma = 0.0, atr = 0.0;
   bool hay_sma = Media(1, InpMaLargo, sma);
   bool hay_atr = AtrSimple(1, ATR_N, atr);

   bool cruda = (t.hour == g_hora_cierre)
                && g_hay_ancla && g_ancla > 0.0
                && hay_sma
                && ((cierre / g_ancla - 1.0) < 0.0)
                && (cierre > sma);

   bool entrada = false;
   bool salida  = false;
   if(dentro)
     {
      barras++;
      bool stop   = cierre < (precio_entr - InpStopAtr * atr_entr);
      bool tiempo = barras >= InpNBarrasSalida;
      if(stop || tiempo)
        { salida = true; dentro = false; barras = 0; }
     }
   else if(cruda && hay_atr)
     {
      entrada = true; dentro = true; barras = 0;
      precio_entr = cierre; atr_entr = atr;
     }

   //--- Conflicto: 0 barras segun el .md (el `else` lo impide).
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
