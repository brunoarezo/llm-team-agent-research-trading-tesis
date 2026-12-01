//+------------------------------------------------------------------+
//| PAIR_msft-amzn_1h_e1f6f032.mq5                                   |
//| Reversion del spread msft-amzn por z-score, con filtro de        |
//| PERCENTIL de volatilidad: la desviacion actual tiene que estar   |
//| por encima de un piso de su propio rango historico reciente.      |
//|                                                                  |
//| EL PERCENTIL CUENTA LA BARRA ACTUAL Y TODA LA VENTANA, VALIDA O  |
//| NO                                                                |
//|   `std.rolling(500, min_periods=z_n).apply(lambda w:             |
//|   (w<=w[-1]).mean()*100)`: el denominador es el LARGO de la      |
//|   ventana (hasta 500 posiciones, contando las que son NaN         |
//|   durante el calentamiento), no solo las validas. Por eso el     |
//|   buffer de aqui guarda TODAS las barras desde InpDesde, con un  |
//|   centinela -1 para las invalidas (NaN nunca cumple `<=`), y no  |
//|   solo las validas como en los otros pares de la tanda.           |
//|                                                                  |
//| EL PERCENTIL SOLO EXISTE CON z_n DESVIACIONES VALIDAS EN LA       |
//| VENTANA                                                            |
//|   `min_periods=z_n` cuenta valores no nulos, no el largo de la   |
//|   ventana: se compara contra el conteo de validas del buffer.     |
//|                                                                  |
//| EL FILTRO DE VOLATILIDAD SOLO BLOQUEA LA ENTRADA                  |
//|   Las ramas de salida no leen `vol_ok`.                           |
//|                                                                  |
//| UNA BARRA SIN z O SIN PERCENTIL NO CUENTA NADA                    |
//|   `if isnan(zi) or isnan(voli): continue`, sin incrementar el    |
//|   contador de plazo.                                              |
//|                                                                  |
//| `std` SE REEMPLAZA POR NaN SI ES CERO SOLO PARA EL z (el          |
//| percentil usa el std crudo, sin ese reemplazo).                   |
//|                                                                  |
//| SIN CONFLICTOS: entrada solo con posicion plana, salida solo con |
//| posicion abierta. Los conf_* del catalogo dan 0.                  |
//|                                                                  |
//| ddof=1, umbrales de entrada no estrictos (`<=`,`>=`), de salida   |
//| no estrictos tambien (`>=`,`<=`).                                 |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

#define VENTANA_PERCENTIL 500

input int      InpZN       = 152;                   // z_n
input double   InpZEntry   = 2.109582973103574;     // z_entry
input double   InpZExit    = 1.094392695087229;     // z_exit
input int      InpHoldMax  = 63;                     // hold_max
input double   InpVolFloor = 10.150587765643397;    // vol_floor
input string   InpSimboloB = "AMZN_TESIS_1H";         // segunda pata
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnesPar arnes;

int posicion = 0;
int dentro   = 0;

//--- FIFO de TODAS las desviaciones de las ultimas VENTANA_PERCENTIL
//--- barras, validas o no (-1.0 = invalida: ninguna std real es negativa).
double   g_std[];
int      g_ns     = 0;
datetime g_ultima = 0;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//--- Log-cociente de la barra `desp`. La pata B se lee por marca de tiempo.
bool Ratio(const int desp, double &salida)
  {
   double ca = iClose(_Symbol, _Period, desp);
   if(ca <= 0.0) return(false);
   double cb = 0.0;
   if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb)) return(false);
   salida = MathLog(ca / cb);
   return(true);
  }

//--- Media y desviacion (ddof=1) de la ventana que TERMINA en `desp`.
//--- Devuelve false si faltan barras; `desv` puede salir 0.0 (std crudo,
//--- sin el reemplazo por NaN que solo aplica al z).
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   double r[];
   ArrayResize(r, n);
   for(int k = 0; k < n; k++)
      if(!Ratio(desp + n - 1 - k, r[k]))
         return(false);
   double suma = 0.0;
   for(int k = 0; k < n; k++) suma += r[k];
   media = suma / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (r[k] - media) * (r[k] - media);
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

void EmpujarStd(const double v)
  {
   if(g_ns < VENTANA_PERCENTIL)
     {
      ArrayResize(g_std, g_ns + 1);
      g_std[g_ns] = v; g_ns++;
      return;
     }
   for(int k = 1; k < g_ns; k++) g_std[k - 1] = g_std[k];
   g_std[g_ns - 1] = v;
  }

//--- Percentil de `actual` dentro del buffer, y conteo de validas. El
//--- buffer YA incluye `actual` en su ultima posicion (se empuja antes).
void PercentilYValidas(const double actual, double &percentil, int &validas)
  {
   int cuenta_le = 0;
   validas = 0;
   for(int k = 0; k < g_ns; k++)
     {
      if(g_std[k] < 0.0)
         continue;                 // centinela invalido: nunca cumple <=
      validas++;
      if(g_std[k] <= actual)
         cuenta_le++;
     }
   percentil = (g_ns > 0) ? (100.0 * cuenta_le / g_ns) : 0.0;
  }

//--- Un paso del fuente sobre la barra `desp`. Si `aplicar`, empuja la
//--- desviacion (valida o -1.0) al buffer ANTES de leer el percentil.
bool PasoIndicadores(const int desp, const bool aplicar, double &z, double &voli, bool &hay_voli)
  {
   double media = 0.0, desv = 0.0, r1 = 0.0;
   bool hay_desv = MediaYDesv(desp, InpZN, media, desv) && Ratio(desp, r1);

   if(aplicar)
      EmpujarStd(hay_desv ? desv : -1.0);

   hay_voli = false;
   if(!hay_desv || desv <= 0.0)
      return(false);                // z usa std.replace(0, NaN)

   z = (r1 - media) / desv;

   int validas = 0;
   double percentil = 0.0;
   PercentilYValidas(desv, percentil, validas);
   if(validas >= InpZN)
     {
      voli     = percentil;
      hay_voli = true;
     }
   return(true);
  }

//--- Rehace el buffer de desviaciones desde la historia.
void Reconstruir(void)
  {
   ArrayResize(g_std, 0);
   g_ns = 0;

   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;

   for(int d = viejo; d >= 2; d--)
     {
      double z = 0.0, voli = 0.0; bool hv = false;
      PasoIndicadores(d, true, z, voli, hv);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   double z = 0.0, voli = 0.0; bool hay_voli = false;
   bool hay_z = PasoIndicadores(1, true, z, voli, hay_voli);

   if(!hay_z || !hay_voli)
      return;                           // z o percentil invalidos: no cuenta nada

   bool vol_ok = (voli >= InpVolFloor);

   bool entrada_larga = false, entrada_corta = false, salida = false;

   if(posicion == 0)
     {
      if(vol_ok && z <= -InpZEntry)      { entrada_larga = true; posicion = 1;  dentro = 0; }
      else if(vol_ok && z >= InpZEntry)  { entrada_corta = true; posicion = -1; dentro = 0; }
     }
   else if(posicion == 1)
     {
      dentro++;
      if(z >= -InpZExit || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }
   else // posicion == -1
     {
      dentro++;
      if(z <= InpZExit || dentro >= InpHoldMax)
        { salida = true; posicion = 0; dentro = 0; }
     }

   if(salida)
      arnes.Cerrar();
   if(entrada_larga)
      arnes.AbrirSpread(true);
   if(entrada_corta)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
