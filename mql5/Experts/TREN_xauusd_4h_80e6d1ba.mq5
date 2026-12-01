//+------------------------------------------------------------------+
//| TREN_xauusd_4h_80e6d1ba.mq5                                      |
//| Continuacion por ruptura del maximo de CIERRES de donchian_n     |
//| barras en el oro 4h con filtro de actividad de tics; salida por  |
//| canal corto de cierres o por plazo maximo.                       |
//|                                                                  |
//| LOS CANALES SON DE CIERRES                                       |
//|   `close.shift(1).rolling(donchian_n).max()` para la entrada y   |
//|   `close.shift(1).rolling(exit_n).min()` para la salida: los dos |
//|   sobre el CIERRE y empezando en la barra 2, nunca sobre         |
//|   high/low.                                                      |
//|                                                                  |
//| LA MEDIA DE VOLUMEN ES FIJA DE 20 BARRAS Y EXCLUYE LA ACTUAL     |
//|   `volume.shift(1).rolling(20).mean()`: el 20 esta escrito en el |
//|   fuente, no es parametro. El ratio compara el volumen de la     |
//|   barra 1 contra la media de las barras 2..21.                   |
//|                                                                  |
//| UNA MEDIA DE VOLUMEN CERO DA RATIO INFINITO, NO VACIO            |
//|   En pandas `v / 0.0` es inf y `inf > vol_mult` es True; solo    |
//|   `0 / 0` da NaN. Se replica tal cual para no inventar una       |
//|   condicion que el motor no tiene.                               |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN DE LA MISMA MAQUINA DE ESTADOS            |
//|   if/else sobre `in_position`; el contador arranca en 0 en la    |
//|   entrada, sube ANTES de la comprobacion y sale con `>=`.        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 10;                  // donchian_n
input double   InpVolMult   = 1.9275802520718206;  // vol_mult
input int      InpExitN     = 3;                   // exit_n
input int      InpHoldMax   = 48;                  // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

#define VOL_VENTANA 20

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;
   double volumen = (double)iVolume(_Symbol, _Period, 1);

   double tope = 0.0, suelo = 0.0, vol_media = 0.0;
   bool hay_tope  = MaxCierres(2, InpDonchianN, tope);
   bool hay_suelo = MinCierres(2, InpExitN, suelo);
   bool hay_vol   = MediaVolumen(2, VOL_VENTANA, vol_media);

   //--- `volume_ratio > vol_mult`. Con media cero el cociente es inf
   //--- (True) salvo que el volumen tambien sea cero: NaN (False).
   bool volumen_ok = false;
   if(hay_vol)
     {
      if(vol_media != 0.0) volumen_ok = (volumen / vol_media > InpVolMult);
      else                 volumen_ok = (volumen > 0.0);
     }

   bool cruda = hay_tope && (c1 > tope) && volumen_ok;

   bool entrada = false, salida = false;
   if(dentro)
     {
      barras++;
      bool canal = hay_suelo && (c1 < suelo);
      if(canal || barras >= InpHoldMax)
        { salida = true; dentro = false; barras = 0; }
     }
   else
     {
      if(cruda)
        { entrada = true; dentro = true; barras = 0; }
     }

   //--- Conflicto: 0 barras (if/else en el fuente). La guarda queda igual.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
