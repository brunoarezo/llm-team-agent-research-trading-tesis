//+------------------------------------------------------------------+
//| TREN_ethusd_1h_9d7d395c.mq5                                      |
//| Ruptura de canal de cierres en ethereum con filtro de expansion  |
//| de volatilidad (ATR contra su propia mediana) y salida por canal |
//| opuesto.                                                          |
//|                                                                  |
//| LOS DOS CANALES VAN DESPLAZADOS; EL ATR NO                        |
//|   `close.shift(1).rolling(n).max()`/`.min()` excluyen la barra   |
//|   que decide; `tr.rolling(atr_periodo).mean()` la incluye.       |
//|                                                                  |
//| LA MEDIANA ES SOBRE atr_mediana_periodo VALORES DE ATR, NO DE    |
//| PRECIOS: se reconstruye la serie de ATR terminando en la barra   |
//| que decide y se toma la mediana.                                  |
//|                                                                  |
//| SIN MAQUINA DE ESTADOS: ENTRIES Y EXITS SON CRUDAS                |
//|   El fuente no lleva bucle con posicion; 0 conflictos y sin      |
//|   Calentar(): todo se recalcula con CopyXxx en cada tick.        |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpNEntrada          = 64;    // n_entrada
input int      InpNSalida           = 50;    // n_salida
input int      InpAtrPeriodo        = 33;    // atr_periodo
input int      InpAtrMedianaPeriodo = 145;   // atr_mediana_periodo
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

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

//--- Mediana de `cuantos` ATR(n_tr) terminando en la barra 1.
bool AtrMediana(const int n_tr, const int cuantos, double &salida)
  {
   int necesarios = cuantos + n_tr - 1;
   int total = necesarios + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, 1, total, h) != total) return(false);
   if(CopyLow(_Symbol,   _Period, 1, total, l) != total) return(false);
   if(CopyClose(_Symbol, _Period, 1, total, c) != total) return(false);

   double tr[];
   ArrayResize(tr, necesarios);
   for(int k = 1; k < total; k++)
     {
      double p = c[k - 1];
      tr[k - 1] = MathMax(h[k] - l[k], MathMax(MathAbs(h[k] - p), MathAbs(l[k] - p)));
     }

   double atr[];
   ArrayResize(atr, cuantos);
   for(int m = 0; m < cuantos; m++)
     {
      double s = 0.0;
      for(int q = m; q < m + n_tr; q++) s += tr[q];
      atr[m] = s / n_tr;
     }

   ArraySort(atr);
   salida = (cuantos % 2 == 1) ? atr[cuantos / 2]
                                : 0.5 * (atr[cuantos / 2 - 1] + atr[cuantos / 2]);
   return(true);
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   double canal_alto = 0.0, canal_bajo = 0.0, atr = 0.0, atr_mediana = 0.0;
   bool hay_alto = MaxCierres(2, InpNEntrada, canal_alto);
   bool hay_bajo = MinCierres(2, InpNSalida, canal_bajo);
   bool hay_atr  = AtrSimple(1, InpAtrPeriodo, atr);
   bool hay_med  = AtrMediana(InpAtrPeriodo, InpAtrMedianaPeriodo, atr_mediana);

   bool expansion   = hay_atr && hay_med && (atr > atr_mediana);
   bool ruptura_alta = hay_alto && (c1 > canal_alto);
   bool ruptura_baja = hay_bajo && (c1 < canal_bajo);

   bool entrada = ruptura_alta && expansion;
   bool salida  = ruptura_baja;

   //--- Conflicto: 0 barras segun el .md. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
