//+------------------------------------------------------------------+
//| CALE_usdjpy_4h_eaab9d41.mq5                                      |
//| Port de "Efecto lunes en el dolar-yen: compra del arranque       |
//| semanal tras cierre debil de la semana previa".                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA "SESION PREVIA" ES EL DIA NATURAL ANTERIOR CON BARRAS          |
//|   El fuente agrupa por `idx.normalize()` y toma `shift(1)` sobre  |
//|   la serie diaria: es el dia anterior CON DATOS, no el de ayer en |
//|   el calendario. En un lunes, ese dia es el viernes.              |
//|                                                                  |
//| Y EL FILTRO EXIGE QUE ESE DIA FUERA VIERNES                       |
//|   `prev_session_dow == 4`. Un lunes tras festivo cuyo dia previo  |
//|   fue jueves no entra, aunque el retorno cumpla.                  |
//|                                                                  |
//| LA VOLATILIDAD ES DE RETORNOS DIARIOS, NO DE BARRAS               |
//|   `daily["ret"].shift(1).rolling(39).std()`: 39 SESIONES, no 39   |
//|   barras de 4h. Confundirlo cambia el umbral por un factor de     |
//|   seis.                                                           |
//|                                                                  |
//| EL OBJETIVO SE CONGELA Y SE COMPARA CONTRA EL MAXIMO              |
//|   `high[i] >= target_price`, no el cierre. Y el ATR de la entrada |
//|   queda fijo; si era NaN el objetivo es infinito y solo cierra la |
//|   fecha limite.                                                   |
//|                                                                  |
//| LA FECHA LIMITE ES LA ULTIMA BARRA DEL MIERCOLES                  |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input double   InpUmbralRet = 0.3362890545059882;   // caida minima en desviaciones
input int      InpVolN      = 39;                   // sesiones de la desviacion
input double   InpTpAtr     = 3.0643977662592414;   // objetivo en ATR
input int      InpAtrN      = 5;                    // ventana del ATR
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

// Tope de barras hacia atras. Con 39 sesiones de retorno y seis barras por
// sesion, unas 250 barras bastan; 900 deja aire para festivos y huecos.
#define TOPE_BARRIDO 900

CTesisArnes arnes;

bool   en_posicion = false;
double objetivo    = 0.0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

long DiaDe(const int desplaz)
  {
   datetime t = iTime(_Symbol, _Period, desplaz);
   return((long)(t / 86400));
  }

int DowDe(const int desplaz)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desplaz), st);
   // day_of_week de MQL5 cuenta domingo 0; pandas cuenta lunes 0.
   return((st.day_of_week + 6) % 7);
  }

//+------------------------------------------------------------------+
//| ¿Es `desplaz` la primera barra de su dia natural?                 |
//+------------------------------------------------------------------+
bool PrimeraDelDia(const int desplaz)
  {
   return(DiaDe(desplaz) != DiaDe(desplaz + 1));
  }

bool UltimaDelDia(const int desplaz)
  {
   if(desplaz == 0) return(false);
   return(DiaDe(desplaz) != DiaDe(desplaz - 1));
  }

//+------------------------------------------------------------------+
//| Retorno de la sesion completa que contiene a `desplaz`: cierre de |
//| su ultima barra dividido por el cierre de la primera.             |
//| Devuelve tambien el desplazamiento de su primera barra.           |
//+------------------------------------------------------------------+
bool RetornoSesion(const int desplaz, double &ret, int &primera)
  {
   long dia = DiaDe(desplaz);
   int ini = desplaz, fin = desplaz;
   while(ini + 1 < TOPE_BARRIDO && DiaDe(ini + 1) == dia) ini++;      // hacia atras
   while(fin > 0 && DiaDe(fin - 1) == dia) fin--;                     // hacia adelante
   double c_ini = iClose(_Symbol, _Period, ini);
   double c_fin = iClose(_Symbol, _Period, fin);
   if(c_ini <= 0.0 || c_fin <= 0.0) return(false);
   ret = c_fin / c_ini - 1.0;
   primera = ini;
   return(true);
  }

//+------------------------------------------------------------------+
//| Primera barra de la sesion anterior a la que contiene `desplaz`.  |
//+------------------------------------------------------------------+
int SesionAnterior(const int desplaz)
  {
   long dia = DiaDe(desplaz);
   for(int k = desplaz; k < TOPE_BARRIDO; k++)
     {
      if(iTime(_Symbol, _Period, k) == 0) return(-1);
      if(DiaDe(k) != dia) return(k);
     }
   return(-1);
  }

bool AtrSimple(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);
   double suma = 0.0;
   for(int i = 1; i < n; i++)
      suma += MathMax(h[i] - l[i],
                      MathMax(MathAbs(h[i] - c[i-1]), MathAbs(l[i] - c[i-1])));
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   // --- entrada: primera barra de un lunes tras un viernes debil ------
   bool entrada = false;
   if(!en_posicion && DowDe(1) == 0 && PrimeraDelDia(1))
     {
      int prev = SesionAnterior(1);
      if(prev >= 0 && DowDe(prev) == 4)   // la sesion previa fue viernes
        {
         double ret_prev;
         int primera_prev;
         if(RetornoSesion(prev, ret_prev, primera_prev))
           {
            // Desviacion de los InpVolN retornos de sesion ANTERIORES al
            // viernes: es shift(1) sobre la serie diaria antes del rolling.
            double v[];
            ArrayResize(v, InpVolN);
            int hallados = 0;
            int cursor = primera_prev;
            bool ok = true;
            while(hallados < InpVolN)
              {
               cursor = SesionAnterior(cursor);
               if(cursor < 0) { ok = false; break; }
               double r;
               int p;
               if(!RetornoSesion(cursor, r, p)) { ok = false; break; }
               v[hallados++] = r;
               cursor = p;
              }
            if(ok)
              {
               double suma = 0.0;
               for(int i = 0; i < InpVolN; i++) suma += v[i];
               double media = suma / InpVolN;
               double acum = 0.0;
               for(int i = 0; i < InpVolN; i++) acum += (v[i]-media)*(v[i]-media);
               double desv = MathSqrt(acum / (InpVolN - 1));
               if(ret_prev < (-InpUmbralRet * desv))
                 {
                  entrada = true;
                  double atr;
                  // El ATR de la barra de entrada; si no hay, objetivo infinito.
                  objetivo = AtrSimple(1, InpAtrN, atr)
                             ? cierre + InpTpAtr * atr : DBL_MAX;
                  en_posicion = true;
                 }
              }
           }
        }
     }

   // --- salida: objetivo tocado por el MAXIMO, o ultima del miercoles --
   bool salida = false;
   if(en_posicion && !entrada)
     {
      bool por_objetivo = iHigh(_Symbol, _Period, 1) >= objetivo;
      bool por_fecha    = (DowDe(1) == 2) && UltimaDelDia(1);
      if(por_objetivo || por_fecha)
        {
         salida = true;
         en_posicion = false;
        }
     }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
