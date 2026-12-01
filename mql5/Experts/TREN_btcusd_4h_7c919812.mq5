//+------------------------------------------------------------------+
//| TREN_btcusd_4h_7c919812.mq5                                      |
//| Cruce de medias en btcusd 4h: entra con la rapida sobre la lenta,|
//| la lenta con pendiente positiva sobre pendiente_lookback barras  |
//| y el cierre sobre la rapida. Sale por cruce bajista de las       |
//| medias o por trailing de trail_pct desde el maximo de cierres de |
//| la posicion.                                                     |
//|                                                                  |
//| LAS MEDIAS INCLUYEN LA BARRA QUE DECIDE (terminan en desp)       |
//|   `rolling(n, min_periods=n).mean()`. La pendiente es            |
//|   ma_lenta(desp) - ma_lenta(desp + pendiente_lookback) > 0: las  |
//|   dos tienen que existir (NaN compara falso).                    |
//|                                                                  |
//| ENTRADA CRUDA; SALIDA DE UN BUCLE CON SU PROPIO en_posicion      |
//|   `entradas` no se filtra por posicion (medido: 4.391 barras con |
//|   entrada, igual a la condicion cruda, sin flanco). El bucle del |
//|   fuente, estando dentro, actualiza el maximo de cierres ANTES   |
//|   de comparar: sale si ma_rapida < ma_lenta o si cierre <        |
//|   max * (1 - trail_pct); al salir hace `continue`, asi que esa   |
//|   barra no reentra en su estado. Fuera, entra con `entradas` y   |
//|   max = cierre. Ese estado no es arnes.Abierto(): difiere en 210 |
//|   barras de 17.075, y por eso el port lleva el bucle aparte.     |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 30 VECES (medido en Python). |
//|   El motor ignora las dos: guarda obligatoria.                   |
//|                                                                  |
//| ESTADO QUE SE CALIENTA: el bucle de salida (g_dentro, g_max).    |
//|   Reconstruir() repasa desde InpDesde hasta la barra 2 (el       |
//|   tester adelanta el arranque sin OnTick). Una media cuya        |
//|   ventana empieza antes de InpDesde no existe, como el NaN del   |
//|   inicio del dataset.                                            |
//|                                                                  |
//| Replicado en Python (suma ingenua de las medias, bucle aparte y  |
//| guarda): mismas 136 operaciones que run_backtest.                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpVentanaRapida     = 28;                    // ventana_rapida
input int      InpVentanaLenta      = 197;                   // ventana_lenta
input int      InpPendienteLookback = 30;                    // pendiente_lookback
input double   InpTrailPct          = 0.04384790366510866;   // trail_pct
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool     g_dentro = false;   // en_posicion del bucle del fuente
double   g_max    = 0.0;     // max_desde_entrada
datetime g_ultima = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de los n cierres que terminan en `desp`. Falso si la
//--- ventana empieza antes de InpDesde.
bool Media(const int desp, const int n, double &salida)
  {
   datetime t0 = iTime(_Symbol, _Period, desp + n - 1);
   if(t0 <= 0 || t0 < InpDesde) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Senales de la barra `desp`: entrada cruda y cruce bajista.
void Senales(const int desp, bool &entrada, bool &bajista)
  {
   entrada = false;
   bajista = false;
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return;
   double rapida = 0.0, lenta = 0.0, lenta_atras = 0.0;
   bool hay_rapida = Media(desp, InpVentanaRapida, rapida);
   bool hay_lenta  = Media(desp, InpVentanaLenta, lenta);
   bool hay_atras  = Media(desp + InpPendienteLookback, InpVentanaLenta, lenta_atras);
   if(!hay_rapida || !hay_lenta) return;
   bajista = (rapida < lenta);
   entrada = hay_atras && (rapida > lenta) && ((lenta - lenta_atras) > 0.0)
             && (c > rapida);
  }

//--- Un paso del bucle del fuente. Verdadero si emite salida.
bool Paso(const int desp, const bool entrada, const bool bajista)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(g_dentro)
     {
      if(c > g_max)
         g_max = c;
      double stop = g_max * (1.0 - InpTrailPct);
      if(bajista || c < stop)
        {
         g_dentro = false;
         g_max    = 0.0;
         return(true);           // `continue`: esta barra no reentra
        }
     }
   if(!g_dentro && entrada)
     {
      g_dentro = true;
      g_max    = c;
     }
   return(false);
  }

void Reconstruir(void)
  {
   g_dentro = false;
   g_max    = 0.0;
   int viejo = Bars(_Symbol, _Period) - 1;
   while(viejo > 2 && iTime(_Symbol, _Period, viejo) < InpDesde)
      viejo--;
   for(int d = viejo; d >= 2; d--)
     {
      bool e = false, b = false;
      Senales(d, e, b);
      Paso(d, e, b);
     }
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- El estado tiene que venir de la barra inmediatamente anterior.
   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   bool entrada = false, bajista = false;
   Senales(1, entrada, bajista);       // cruda: se emite aunque haya posicion
   bool salida = Paso(1, entrada, bajista);

   //--- Conflicto: 30 barras medidas en Python. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
