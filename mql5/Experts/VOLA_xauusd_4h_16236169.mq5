//+------------------------------------------------------------------+
//| VOLA_xauusd_4h_16236169.mq5                                      |
//| Port de "Venta de prima de volatilidad en el oro: compra tras    |
//| contraccion del rango realizado frente a su propia normal".       |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL ATR ES MEDIA SIMPLE DEL TRUE RANGE, NO ES iATR                |
//|   `tr.rolling(n).mean()`. `iATR` usa suavizado de Wilder y da    |
//|   otra serie: el ratio corto/largo se desplaza y las señales     |
//|   con el. Se calcula a mano.                                      |
//|                                                                  |
//| NINGUNA VENTANA LLEVA shift                                       |
//|   Los dos ATR y la media larga INCLUYEN la barra que decide, asi |
//|   que las tres empiezan en la barra 1. Esta estrategia no tiene  |
//|   canales desplazados, al reves que las de Donchian.              |
//|                                                                  |
//| EL RATIO NECESITA LAS DOS VENTANAS COMPLETAS                      |
//|   `ratio = atr_corto / atr_largo` con min_periods en ambas. Es   |
//|   NaN mientras falte cualquiera, y con NaN las dos comparaciones |
//|   —`ratio < r_entrada` y `ratio > r_salida`— dan False. O sea    |
//|   que durante el calentamiento no hay ni entrada ni salida por   |
//|   volatilidad; la salida por media si puede disparar sola.        |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCorto   = 15;                   // ventana del ATR corto (n_corto)
input int      InpNLargo   = 44;                   // ventana del ATR largo (n_largo)
input double   InpREntrada = 0.8392160954497974;   // ratio que marca calma (r_entrada)
input double   InpRSalida  = 0.9267049891257508;   // ratio que marca vuelta de vol (r_salida)
input string   InpSalida   = "trades_mt5.csv";
input datetime InpDesde    = D'2018.01.01';
input datetime InpHasta    = D'2026.05.09';

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| True Range de `periodo` barras terminando en `desplaz`.          |
//| tr[periodo-1] es la barra `desplaz`; tr[0] la mas vieja.          |
//| Necesita un cierre extra: el TR mira el cierre de la barra       |
//| anterior.                                                         |
//+------------------------------------------------------------------+
bool TrSerie(const int desplaz, const int periodo, double &tr[])
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);

   ArrayResize(tr, periodo);
   for(int k = 1; k < n; k++)
     {
      double previo = c[k - 1];
      tr[k - 1] = MathMax(h[k] - l[k],
                          MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }
   return(true);
  }

bool MediaTr(const int desplaz, const int periodo, double &salida)
  {
   double tr[];
   if(!TrSerie(desplaz, periodo, tr)) return(false);
   double suma = 0.0;
   for(int i = 0; i < periodo; i++) suma += tr[i];
   salida = suma / periodo;
   return(true);
  }

bool MediaCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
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

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   double atr_corto, atr_largo, media_largo;
   // Las tres ventanas INCLUYEN la barra que decide: empiezan en la 1.
   bool hay_corto = MediaTr(1, InpNCorto, atr_corto);
   bool hay_largo = MediaTr(1, InpNLargo, atr_largo);
   bool hay_media = MediaCierres(1, InpNLargo, media_largo);

   // `ratio` es NaN si falta cualquiera de los dos ATR; con NaN las dos
   // comparaciones dan False.
   bool hay_ratio = hay_corto && hay_largo && atr_largo != 0.0;
   double ratio   = hay_ratio ? atr_corto / atr_largo : 0.0;

   bool calma      = hay_ratio && ratio < InpREntrada;
   bool vuelve_vol = hay_ratio && ratio > InpRSalida;
   bool tendencia  = hay_media && cierre > media_largo;
   bool rompe      = hay_media && cierre < media_largo;

   bool entrada = calma && tendencia;
   bool salida  = vuelve_vol || rompe;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
