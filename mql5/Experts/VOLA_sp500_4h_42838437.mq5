//+------------------------------------------------------------------+
//| VOLA_sp500_4h_42838437.mq5                                       |
//| Compra tras un cierre de panico (caida mayor que k ATR en        |
//| retorno) con expansion del volumen de tics en el S&P 500; sale   |
//| al recuperar una media corta o por tiempo.                       |
//|                                                                  |
//| LA CAIDA SE MIDE EN RETORNO, NO EN PUNTOS                        |
//|   `ret < -k_atr * atr / close`: el retorno simple de la barra    |
//|   contra el ATR expresado como fraccion del cierre de la MISMA   |
//|   barra. Todo (ATR, media de volumen, media de salida) incluye   |
//|   la barra que decide; ninguna ventana lleva shift.              |
//|                                                                  |
//| ENTRADAS CRUDAS Y SIN `continue` EN LA SALIDA                    |
//|   `entries` se devuelve sin filtrar (1.117 entradas para 633     |
//|   operaciones): en un mercado que cae la senal se repite barra   |
//|   tras barra. La maquina interna comprueba la salida y despues,  |
//|   sin `else`, la entrada: la barra que sale puede reentrar. Dos  |
//|   veces coinciden y el motor no hace nada; de ahi la guarda.     |
//|                                                                  |
//| EL VOLUMEN ES EL DE TICS                                         |
//|   `df["volume"]` es el del parquet, sembrado como tick_volume.   |
//|   Se lee con iTickVolume y CopyTickVolume.                       |
//|                                                                  |
//| Conflictos entrada/salida en la misma barra: 2.                  |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpN       = 20;                 // n
input double   InpKAtr    = 0.6880130724809471; // k_atr
input double   InpVolMult = 1.0049088132341657; // vol_mult
input int      InpExitMa  = 14;                 // exit_ma
input int      InpHoldMax = 30;                 // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  cuenta = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media simple de `n` cierres terminando en `desp`.
bool Media(const int desp, const int n, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
   return(true);
  }

//--- Media simple del volumen de tics de `n` barras terminando en `desp`.
bool MediaVolumen(const int desp, const int n, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//--- ATR de media SIMPLE terminando en `desp`.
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

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   double c2 = iClose(_Symbol, _Period, 2);
   if(c1 <= 0.0)
      return;

   double atr = 0.0, vol_medio = 0.0, ma = 0.0;
   bool hay_atr = AtrSimple(1, InpN, atr);
   bool hay_vm  = MediaVolumen(1, InpN, vol_medio);
   bool hay_ma  = Media(1, InpExitMa, ma);

   double volumen = (double)iTickVolume(_Symbol, _Period, 1);

   //--- Senal cruda: retorno bajo el umbral, volumen anomalo y cierre bajista.
   bool entrada = false;
   if(hay_atr && hay_vm && c2 > 0.0)
     {
      double ret    = c1 / c2 - 1.0;
      double umbral = -InpKAtr * (atr / c1);
      entrada = (ret < umbral) && (volumen > InpVolMult * vol_medio) && (c1 < c2);
     }

   bool salida = false;
   if(dentro)
     {
      cuenta++;
      bool recuperado = hay_ma && (c1 > ma);
      if(recuperado || cuenta >= InpHoldMax)
        {
         salida = true;
         dentro = false;
         cuenta = 0;
        }
     }

   //--- Sin `continue`: la barra que sale puede reentrar internamente.
   if(entrada && !dentro)
     {
      dentro = true;
      cuenta = 0;
     }

   //--- Conflicto: 2 barras. El motor ignora las dos. Ver la cabecera.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
