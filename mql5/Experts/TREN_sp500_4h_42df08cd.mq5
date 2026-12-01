//+------------------------------------------------------------------+
//| TREN_sp500_4h_42df08cd.mq5                                       |
//| Compra del retroceso a la banda inferior dentro de una tendencia |
//| alcista de largo plazo, con filtro de expansion de tics.         |
//|                                                                  |
//| LA SALIDA SALE DE UNA MAQUINA DE ESTADOS, NO DE UNA FORMULA      |
//|   El fuente recorre las barras con `in_position` y               |
//|   `bars_in_position`: al entrar pone el contador a cero y NO     |
//|   comprueba salida en esa misma barra; desde la siguiente suma   |
//|   uno y cierra si el cierre vuelve por encima de `band_ma` o si  |
//|   el contador llega a hold_max = 8. Por eso hay 222 entradas y   |
//|   solo 136 salidas: las entradas que caen con la posicion ya     |
//|   abierta no hacen nada, ni en el fuente ni en el motor.         |
//|                                                                  |
//| EL ESTADO SE RECONSTRUYE DESDE LA HISTORIA                       |
//|   El tester adelanta el arranque y no dispara OnTick sobre las   |
//|   ~100 barras que deja atras. Acumular `in_position` "al pasar"  |
//|   arrancaria con un estado que no es el de pandas. Aqui, si el   |
//|   buffer no termina en la barra anterior a la que se procesa     |
//|   -primer OnTick o cualquier hueco-, la maquina se replica desde |
//|   la barra mas vieja posterior a InpDesde. La primera entrada    |
//|   real cae en la barra 625, asi que en la practica el replay del |
//|   primer tick no encuentra nada, que es exactamente lo correcto. |
//|                                                                  |
//| LA DESVIACION DE LA BANDA ES ddof=1                              |
//|   `close.rolling(band_n).std()` sin argumento divide por n-1.    |
//|   Con ddof=0 la banda inferior quedaria mas alta y el retroceso  |
//|   dispararia menos veces.                                        |
//|                                                                  |
//| El volumen es el de TICS: es lo que trae el parquet sembrado.    |
//| Conflicto entrada+salida: 0 barras medidas; la guarda queda.     |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpTrendN  = 282;                  // trend_n
input int      InpBandN   = 22;                   // band_n
input double   InpBandK   = 1.4128391404891059;   // band_k
input double   InpVolMult = 1.9801250387198173;   // vol_mult
input int      InpHoldMax = 8;                    // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define VENTANA_VOLUMEN 50

CTesisArnes arnes;

//--- Estado del fuente: in_position / bars_in_position.
bool     g_dentro = false;
int      g_barras = 0;
datetime g_ultima = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en la barra `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Media y desviacion muestral (ddof=1) de `n` cierres hasta `desp`.
bool MediaYDesv(const int desp, const int n, double &media, double &desv)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   media = s / n;
   double sc = 0.0;
   for(int k = 0; k < n; k++) sc += (c[k] - media) * (c[k] - media);
   desv = MathSqrt(sc / (n - 1));
   return(true);
  }

//--- Media simple del volumen de tics de `n` barras hasta `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- `entries` cruda de la barra `desp`. Falso si falta ventana: en pandas
//--- las tres comparaciones contra NaN son falsas.
bool Entrada(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0)
      return(false);

   double tendencia = 0.0;
   if(!Media(desp, InpTrendN, tendencia) || c <= tendencia)
      return(false);

   double banda = 0.0, desv = 0.0;
   if(!MediaYDesv(desp, InpBandN, banda, desv))
      return(false);
   if(c >= banda - InpBandK * desv)
      return(false);

   double vol_media = 0.0;
   if(!MediaVolumen(desp, VENTANA_VOLUMEN, vol_media))
      return(false);
   double volumen = (double)iVolume(_Symbol, _Period, desp);
   return(volumen > InpVolMult * vol_media);
  }

//--- Un paso de la maquina de estados sobre la barra `desp`.
//--- Devuelve verdadero si esa barra emite salida.
bool Paso(const int desp)
  {
   if(g_dentro)
     {
      g_barras++;
      double banda = 0.0;
      bool vuelta = Media(desp, InpBandN, banda)
                    && (iClose(_Symbol, _Period, desp) > banda);
      if(vuelta || g_barras >= InpHoldMax)
        {
         g_dentro = false;
         g_barras = 0;
         return(true);
        }
      return(false);
     }
   if(Entrada(desp))
     {
      g_dentro = true;
      g_barras = 0;
     }
   return(false);
  }

//--- Replica la maquina desde la barra mas vieja posterior a InpDesde hasta
//--- la 2. Ver la cabecera: el tester no dispara OnTick sobre esa historia.
void Reconstruir(void)
  {
   g_dentro = false;
   g_barras = 0;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
      Paso(d);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- El estado tiene que venir de la barra inmediatamente anterior.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   //--- `entries` es cruda: se emite aunque haya posicion abierta.
   bool entrada = Entrada(1);
   bool salida  = Paso(1);

   //--- Conflicto: 0 barras medidas. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
