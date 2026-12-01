//+------------------------------------------------------------------+
//| TREN_btcusd_4h_901df336.mq5                                      |
//| Ruptura de canal de cierres en bitcoin con filtro de             |
//| participacion (volumen contra su propia media) y salida por      |
//| canal opuesto o trailing de ATR sobre el maximo desde la entrada.|
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS (CopyTickVolume/iVolume)                 |
//|   Es lo que trae el parquet sembrado. `vol_media` excluye la     |
//|   barra actual (`volume.shift(1)`); el volumen de la barra si se |
//|   usa sin desplazar.                                              |
//|                                                                  |
//| EL ATR DEL TRAILING USA EL MISMO PERIODO QUE LA MEDIA DE VOLUMEN  |
//|   `tr.rolling(n_vol).mean()`, SIN desplazar: el de la propia      |
//|   barra en curso, recalculado en cada paso dentro de la posicion.|
//|                                                                  |
//| ENTRIES ES CRUDA; LA SALIDA SALE DE LA MAQUINA DE ESTADOS         |
//|   `entries` se devuelve sin filtrar por posicion; el maximo       |
//|   desde la entrada (`max_desde_entrada`) es exacto y se repone   |
//|   solo con Calentar() desde la barra mas vieja posterior a       |
//|   InpDesde. Sin conflictos en el `.md` (0).                       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNEntrada = 27;                   // n_entrada
input int      InpNSalida  = 44;                   // n_salida
input int      InpNVol     = 46;                   // n_vol
input double   InpVolMult  = 1.2321934945441493;   // vol_mult
input double   InpAtrMult  = 2.7855670756727893;   // atr_mult
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool     g_dentro   = false;
double   g_max_desde = 0.0;
datetime g_ultima   = 0;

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

//--- Senal de entrada cruda de la barra `desp`.
bool Entrada(const int desp)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);

   double canal_max = 0.0;
   if(!MaxCierres(desp + 1, InpNEntrada, canal_max)) return(false);
   if(c <= canal_max) return(false);

   double vol_media = 0.0;
   if(!MediaVolumen(desp + 1, InpNVol, vol_media) || vol_media <= 0.0) return(false);
   double volumen = (double)iVolume(_Symbol, _Period, desp);
   double vol_ratio = volumen / vol_media;

   return(vol_ratio > InpVolMult);
  }

//--- Un paso de la maquina de estados sobre la barra `desp`.
bool Paso(const int desp)
  {
   if(!g_dentro)
     {
      if(Entrada(desp))
        {
         g_dentro    = true;
         g_max_desde = iClose(_Symbol, _Period, desp);
        }
      return(false);
     }

   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);
   if(c > g_max_desde) g_max_desde = c;

   double canal_min = 0.0;
   bool salida_canal = MinCierres(desp + 1, InpNSalida, canal_min) && (c < canal_min);

   double atr = 0.0;
   bool salida_atr = AtrSimple(desp, InpNVol, atr) && (c < (g_max_desde - InpAtrMult * atr));

   if(salida_canal || salida_atr)
     {
      g_dentro = false;
      return(true);
     }
   return(false);
  }

void Reconstruir(void)
  {
   g_dentro = false;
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

   if(g_ultima != iTime(_Symbol, _Period, 2))
      Reconstruir();
   g_ultima = iTime(_Symbol, _Period, 1);

   //--- `entries` es cruda: se emite aunque haya posicion abierta.
   bool entrada = Entrada(1);
   bool salida  = Paso(1);

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
