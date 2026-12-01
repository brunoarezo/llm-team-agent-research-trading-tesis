//+------------------------------------------------------------------+
//| BREA_xagusd_2h_0abd5775.mq5                                      |
//| Port de "Ruptura de canal de Donchian en la plata con filtro de  |
//| participacion por tics".                                          |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL PRIMER PORT QUE USA VOLUMEN                                    |
//|   Funciona porque `siembra.py` mete el volumen del repo en el    |
//|   `tick_volume` de las M1 sinteticas y MT5 lo agrega por suma,   |
//|   asi que `iVolume` en la barra 2h devuelve exactamente nuestro  |
//|   volumen. En la etapa 1 el filtro es el mismo dato.              |
//|                                                                  |
//|   En la etapa 2, sobre XAGUSD real, el volumen es el del broker  |
//|   y tiene otra escala. Es esperado y no se corrige: contra la    |
//|   etapa 2 no se itera.                                            |
//|                                                                  |
//| EL CANAL EXCLUYE LA BARRA QUE DECIDE; LA MEDIA DE VOLUMEN NO     |
//|   `high.shift(1).rolling(don_n)` desplaza ANTES de la ventana,   |
//|   que es lo mismo que desplazar despues: la ventana va de la     |
//|   barra 2 a la don_n+1.                                           |
//|                                                                  |
//|   `volume.rolling(vol_avg_n).mean()` NO lleva shift, asi que su  |
//|   ventana INCLUYE la barra que decide y empieza en la 1. El      |
//|   umbral se compara contra el volumen de esa misma barra, que    |
//|   por tanto entra en su propia media.                             |
//|                                                                  |
//| LA SALIDA ES UNA SOLA CONDICION                                   |
//|   `exits = close < donchian_low_exit`. Sin canal no hay salida.  |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpDonN     = 22;                    // canal de ruptura (don_n)
input int      InpExitN    = 37;                    // canal de salida (exit_n)
input int      InpVolAvgN  = 49;                    // media de volumen (vol_avg_n)
input double   InpMult     = 1.9560882843592302;    // multiplicador del umbral (mult)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltos(const int desplaz, const int periodo, double &salida)
  {
   double h[];
   if(CopyHigh(_Symbol, _Period, desplaz, periodo, h) != periodo) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }

bool MinBajos(const int desplaz, const int periodo, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desplaz, periodo, l) != periodo) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }

bool MediaVolumen(const int desplaz, const int periodo, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desplaz, periodo, v) != periodo) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += (double)v[i];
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

   double volumen = (double)iVolume(_Symbol, _Period, 1);

   double canal_alto, canal_bajo, vol_medio;
   // Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxAltos(2, InpDonN, canal_alto);
   bool hay_bajo = MinBajos(2, InpExitN, canal_bajo);
   // La media de volumen la INCLUYE: empieza en la 1.
   bool hay_vol  = MediaVolumen(1, InpVolAvgN, vol_medio);

   // `entries = (close > donchian_high) & (volume > mult * vol_avg)` — un AND.
   bool entrada = hay_alto && hay_vol
                  && cierre > canal_alto
                  && volumen > InpMult * vol_medio;

   // `exits = close < donchian_low_exit` — una sola condicion.
   bool salida = hay_bajo && cierre < canal_bajo;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
