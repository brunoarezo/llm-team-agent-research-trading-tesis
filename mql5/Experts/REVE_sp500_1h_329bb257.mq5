//+------------------------------------------------------------------+
//| REVE_sp500_1h_329bb257.mq5                                       |
//| Port de "Reversion intradia del S&P tras cierre debil en la      |
//| sesion europea, con entrada en la ventana previa a la apertura   |
//| de Nueva York".                                                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LAS HORAS SON ESTRUCTURALES, NO PARAMETROS                        |
//|   15 abre Nueva York y 21 la cierra, en el reloj de las barras.   |
//|                                                                  |
//| EL RETORNO NOCTURNO COMPARA DOS BARRAS PASADAS, NO LA ACTUAL      |
//|   close.shift(1) / last_ny_close.shift(1) - 1: el cierre de la    |
//|   ultima barra nocturna contra el cierre de Nueva York del dia    |
//|   anterior, ambos vistos desde la barra ANTERIOR a la que decide. |
//|   Usar el cierre de la barra de las 15 seria mirar el presente.   |
//|                                                                  |
//| LA VOLATILIDAD SE MIDE SOBRE UNA OBSERVACION POR DIA              |
//|   night_return.dropna().rolling(n_vol).std().shift(1): la         |
//|   desviacion de los n_vol retornos nocturnos ANTERIORES, no de    |
//|   las n_vol barras anteriores. Son escalas distintas por un       |
//|   factor de 23. Y es la desviacion MUESTRAL de pandas (ddof=1).   |
//|                                                                  |
//| EL MINIMO NOCTURNO ES UN cummin POR BLOQUE                        |
//|   El bloque va desde la barra siguiente al cierre de Nueva York   |
//|   hasta el cierre siguiente, inclusive, y solo entran en el       |
//|   minimo las barras FUERA de la sesion. Si todavia no hubo        |
//|   ninguna, el nivel es NaN y el stop no puede disparar.           |
//|                                                                  |
//| LA SALIDA NO TIENE ESTADO                                         |
//|   Es una mascara: cierre de sesion, o minimo perforado dentro de  |
//|   la sesion. Quien ignora las salidas fuera de posicion es el     |
//|   motor, igual que el arnes aqui.                                 |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpUmbralCaida = 0.5100955669763194;   // caida minima en desviaciones
input int      InpNTendencia  = 440;                  // media del filtro de tendencia
input int      InpNVol        = 14;                   // noches de la desviacion
input string   InpSalida      = "trades_mt5.csv";
input datetime InpDesde       = D'2018.01.01';
input datetime InpHasta       = D'2026.05.09';

#define HORA_APERTURA_NY 15
#define HORA_CIERRE_NY   21
// Tope de los barridos hacia atras. Con una observacion por dia, catorce
// noches son unas 330 barras; 1500 deja aire de sobra para los festivos.
#define TOPE_BARRIDO   1500

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int HoraDe(const int desplaz)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desplaz), st);
   return(st.hour);
  }

//+------------------------------------------------------------------+
//| Ultimo cierre de Nueva York en `desplaz` o antes (el ffill).      |
//+------------------------------------------------------------------+
bool UltimoCierreNy(const int desplaz, double &salida)
  {
   for(int k = desplaz; k < desplaz + TOPE_BARRIDO; k++)
     {
      if(iTime(_Symbol, _Period, k) == 0) return(false);
      if(HoraDe(k) == HORA_CIERRE_NY)
        {
         salida = iClose(_Symbol, _Period, k);
         return(salida != 0.0);
        }
     }
   return(false);
  }

//+------------------------------------------------------------------+
//| Retorno nocturno de la barra de apertura situada en `desplaz`.    |
//+------------------------------------------------------------------+
bool RetornoNocturno(const int desplaz, double &salida)
  {
   double cierre_previo = iClose(_Symbol, _Period, desplaz + 1);
   double referencia;
   if(cierre_previo == 0.0) return(false);
   if(!UltimoCierreNy(desplaz + 1, referencia)) return(false);
   salida = cierre_previo / referencia - 1.0;
   return(true);
  }

//+------------------------------------------------------------------+
//| Desviacion muestral de los `InpNVol` retornos nocturnos que hay   |
//| ANTES de la barra de apertura situada en `desplaz`.               |
//+------------------------------------------------------------------+
bool VolNocturna(const int desplaz, double &salida)
  {
   double v[];
   ArrayResize(v, InpNVol);
   int hallados = 0;
   for(int k = desplaz + 1; k < desplaz + TOPE_BARRIDO && hallados < InpNVol; k++)
     {
      if(iTime(_Symbol, _Period, k) == 0) return(false);
      if(HoraDe(k) != HORA_APERTURA_NY) continue;
      double r;
      if(!RetornoNocturno(k, r)) return(false);
      v[hallados++] = r;
     }
   if(hallados < InpNVol) return(false);

   double suma = 0.0;
   for(int i = 0; i < InpNVol; i++) suma += v[i];
   double media = suma / InpNVol;
   double acum = 0.0;
   for(int i = 0; i < InpNVol; i++) acum += (v[i] - media) * (v[i] - media);
   salida = MathSqrt(acum / (InpNVol - 1));   // ddof=1, como pandas
   return(true);
  }

//+------------------------------------------------------------------+
//| Minimo de las barras FUERA de sesion del bloque en curso.         |
//+------------------------------------------------------------------+
bool MinimoNocturno(double &salida)
  {
   bool hay = false;
   double minimo = 0.0;
   for(int k = 1; k < TOPE_BARRIDO; k++)
     {
      if(iTime(_Symbol, _Period, k) == 0) break;
      int h = HoraDe(k);
      // El cierre de Nueva York cierra el bloque, pero la barra 1 puede ser
      // ese cierre y entonces el bloque es el suyo.
      if(k > 1 && h == HORA_CIERRE_NY) break;
      if(h < HORA_APERTURA_NY || h > HORA_CIERRE_NY)
        {
         double b = iLow(_Symbol, _Period, k);
         if(!hay || b < minimo) { minimo = b; hay = true; }
        }
     }
   salida = minimo;
   return(hay);
  }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo)
      return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   int hora = HoraDe(1);
   bool es_apertura = (hora == HORA_APERTURA_NY);
   bool es_cierre   = (hora == HORA_CIERRE_NY);
   bool en_sesion   = (hora >= HORA_APERTURA_NY && hora <= HORA_CIERRE_NY);

   // --- entrada ------------------------------------------------------
   bool entrada = false;
   if(es_apertura)
     {
      double retorno, vol, sma;
      double cierre_previo = iClose(_Symbol, _Period, 2);
      if(RetornoNocturno(1, retorno) && VolNocturna(1, vol)
         && MediaCierres(2, InpNTendencia, sma) && cierre_previo != 0.0)
        {
         bool cayo = retorno < (-InpUmbralCaida * vol);
         bool en_tendencia = cierre_previo > sma;
         entrada = cayo && en_tendencia;
        }
     }

   // --- salida: mascara pura, sin estado -----------------------------
   double minimo_noche;
   bool hay_minimo = MinimoNocturno(minimo_noche);
   bool stop = en_sesion && hay_minimo
               && iLow(_Symbol, _Period, 1) < minimo_noche;
   bool salida = es_cierre || stop;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
