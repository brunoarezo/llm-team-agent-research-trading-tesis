//+------------------------------------------------------------------+
//| TREN_usdjpy_2h_e6e4f22b.mq5                                      |
//| Port de "Momentum de plazo medio en USD/JPY con filtro de         |
//| pendiente y salida por canal".                                    |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| SIN MAQUINA DE ESTADOS                                            |
//|   El fuente calcula las dos series con expresiones booleanas      |
//|   puras: no hay `position` que arrastrar. El motor de Python      |
//|   decide con ellas cuando abrir y cerrar, y aca hace lo mismo el  |
//|   arnes.                                                          |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaLen    = 27;   // ventana de la media
input int      InpSlopeLag = 6;    // barras para medir la pendiente
input int      InpMomLen   = 18;   // ventana del momentum
input int      InpExitLen  = 20;   // canal inferior de salida
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;
int barras_vistas = 0;
int sin_datos = 0;
int con_entrada = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason)
  {
   arnes.Fin();
   PrintFormat("DIAG barras=%d sin_datos=%d con_entrada=%d", barras_vistas, sin_datos, con_entrada);
  }

//+------------------------------------------------------------------+
//| Media simple de los `periodo` cierres que terminan en `desplaz`.  |
//+------------------------------------------------------------------+
bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo)
      return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += c[i];
   salida = suma / periodo;
   return(true);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   barras_vistas++;
   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      { sin_datos++; return; }

   // Media en la barra 1 y la misma media `slope_lag` barras antes: la
   // pendiente es la diferencia, igual que `sma - sma.shift(slope_lag)`.
   double sma, sma_previa;
   if(!MediaCierres(1, InpMaLen, sma))
      { sin_datos++; return; }
   if(!MediaCierres(1 + InpSlopeLag, InpMaLen, sma_previa))
      { sin_datos++; return; }

   // `close.pct_change(mom_len)`: contra el cierre de mom_len barras antes.
   double cierre_viejo = iClose(_Symbol, _Period, 1 + InpMomLen);
   if(cierre_viejo == 0.0)
      { sin_datos++; return; }
   double momentum = cierre / cierre_viejo - 1.0;

   // Canal inferior con barras PREVIAS a la 1: el `.shift(1)` del fuente.
   double l[];
   if(CopyLow(_Symbol, _Period, 2, InpExitLen, l) != InpExitLen)
      { sin_datos++; return; }
   double canal_bajo = l[ArrayMinimum(l)];

   bool entrada = (cierre > sma) && (sma - sma_previa > 0.0) && (momentum > 0.0);
   bool salida  = (cierre < sma) || (cierre < canal_bajo);

   // Las dos a la vez: vectorbt ignora ambas y mantiene (decisions/0074).
   if(entrada) con_entrada++;
   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
