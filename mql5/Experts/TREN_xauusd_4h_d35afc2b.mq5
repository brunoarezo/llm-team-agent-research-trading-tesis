//+------------------------------------------------------------------+
//| TREN_xauusd_4h_d35afc2b.mq5                                      |
//| Continuacion en el oro 4h filtrada por la PROPORCION de cierres  |
//| al alza de las ultimas pers_n barras, mas media de tendencia y   |
//| participacion creciente del volumen de tics.                     |
//|                                                                  |
//| LA PERSISTENCIA ES UNA MEDIA DE INDICADORAS, NO UN CONTADOR      |
//|   `(close > close.shift(1)).astype(float).rolling(pers_n).mean()`|
//|   La ventana termina en la barra que decide, asi que necesita    |
//|   pers_n+1 cierres: la comparacion de la barra mas antigua de la |
//|   ventana mira una barra mas atras.                              |
//|                                                                  |
//| LOS DOS UMBRALES DE PERSISTENCIA SON DISTINTOS                   |
//|   Entra con `> pers_umbral` (0,5616) y sale con `< 0.5`: el 0.5  |
//|   esta escrito en el fuente y NO es el parametro. Entre 0,5 y    |
//|   0,5616 no hay ni entrada ni salida por este lado.              |
//|                                                                  |
//| LAS DOS MEDIAS DE VOLUMEN INCLUYEN LA BARRA QUE DECIDE           |
//|   `volume.rolling(n).mean()` sin shift, las dos; la condicion es |
//|   `rapido > lento`, estricta.                                    |
//|                                                                  |
//| LAS DOS SENALES SON CRUDAS                                       |
//|   1.783 entradas y 6.605 salidas para 322 operaciones. Sin       |
//|   estado propio: filtra el motor.                                |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpPersN      = 6;                    // pers_n
input double   InpPersUmbral = 0.5616225018533043;   // pers_umbral
input int      InpTendN      = 93;                   // tend_n
input int      InpVolRapido  = 15;                   // vol_rapido
input int      InpVolLento   = 43;                   // vol_lento
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- Proporcion de cierres al alza de las pers_n barras que terminan en
//--- la barra 1. Necesita pers_n+1 cierres. Ver la cabecera.
bool Persistencia(double &salida)
  {
   int total = InpPersN + 1;
   double c[];
   if(CopyClose(_Symbol, _Period, 1, total, c) != total) return(false);
   double s = 0.0;
   for(int k = 1; k < total; k++)
      if(c[k] > c[k - 1]) s += 1.0;
   salida = s / InpPersN;
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double pers = 0.0, tend = 0.0, rapido = 0.0, lento = 0.0;
   bool hay_pers  = Persistencia(pers);
   bool hay_tend  = Media(1, InpTendN, tend);
   bool hay_rap   = MediaVolumen(1, InpVolRapido, rapido);
   bool hay_lento = MediaVolumen(1, InpVolLento, lento);

   bool participacion = hay_rap && hay_lento && (rapido > lento);
   bool alcista       = hay_tend && (c1 > tend);

   bool entrada = hay_pers && (pers > InpPersUmbral) && alcista && participacion;

   bool pers_baja = hay_pers && (pers < 0.5);
   bool bajo_media = hay_tend && (c1 < tend);
   bool salida = pers_baja || bajo_media;

   //--- Conflicto: 0 barras. La guarda queda igual, por uniformidad.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
