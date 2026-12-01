//+------------------------------------------------------------------+
//| VOLA_sp500_4h_55929950.mq5                                       |
//| Port de "Venta de prima de volatilidad en el S&P: compra tras    |
//| expansion de rango a la baja sin nuevo minimo".                   |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| MISMO PATRON DE COLA QUE VOLA_xauusd_4h_a554ff62                 |
//|   Las salidas se calculan por cada entrada CRUDA recorriendo     |
//|   hacia adelante, incluidas las entradas que el motor ignora por |
//|   estar ya en posicion. Hace falta una cola de pendientes; con   |
//|   un solo estado se pierden las salidas de las solapadas.         |
//|                                                                  |
//| AQUI LA REFERENCIA ES EL MAXIMO DE LA PROPIA BARRA DE ENTRADA    |
//|   `target_high = high_vals[idx]`, no el de la anterior. Es la    |
//|   diferencia con a554ff62, que usa `high.shift(1)`. Copiar aquel |
//|   port sin mirar este detalle desplazaria todas las salidas.      |
//|                                                                  |
//| EL ATR Y EL MINIMO VAN DESPLAZADOS; EL TRUE RANGE NO             |
//|   `tr.rolling(atr_n).mean().shift(1)` y                          |
//|   `low.rolling(atr_n).min().shift(1)` EXCLUYEN la barra que      |
//|   decide y empiezan en la 2. El `tr` del numerador es el de la   |
//|   barra 1. Es decir: se compara el rango de HOY contra la normal |
//|   de AYER hacia atras.                                            |
//|                                                                  |
//| LA BARRA TIENE QUE SER BAJISTA Y NO HACER MINIMO NUEVO           |
//|   `close < open` y `~(low <= rolling_min_low)`. La segunda es    |
//|   una negacion sobre una serie que viene de `.astype(float)`,    |
//|   pero se convierte a bool ANTES de negar, asi que aqui no pasa  |
//|   lo de decisions/0101.                                           |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpAtrN      = 36;                   // ventana del ATR y del minimo (atr_n)
input double   InpExpMult   = 2.4465684253935076;   // expansion minima (expansion_mult)
input int      InpHoldBars  = 13;                   // plazo de la salida (hold_bars)
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

#define MAX_PENDIENTES 64

CTesisArnes arnes;

double pend_target_high[MAX_PENDIENTES];
int    pend_restantes[MAX_PENDIENTES];
bool   pend_viva[MAX_PENDIENTES];

int OnInit()
  {
   for(int i = 0; i < MAX_PENDIENTES; i++) pend_viva[i] = false;
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }
void OnDeinit(const int reason) { arnes.Fin(); }

bool TrDe(const int desplaz, double &salida)
  {
   double h = iHigh(_Symbol, _Period, desplaz);
   double l = iLow(_Symbol, _Period, desplaz);
   double p = iClose(_Symbol, _Period, desplaz + 1);
   if(h == 0.0 || l == 0.0 || p == 0.0) return(false);
   salida = MathMax(h - l, MathMax(MathAbs(h - p), MathAbs(l - p)));
   return(true);
  }

//+------------------------------------------------------------------+
//| Media simple del True Range de `periodo` barras desde `desplaz`. |
//+------------------------------------------------------------------+
bool MediaTr(const int desplaz, const int periodo, double &salida)
  {
   int n = periodo + 1;
   double h[], l[], c[];
   if(CopyHigh(_Symbol,  _Period, desplaz, n, h) != n) return(false);
   if(CopyLow(_Symbol,   _Period, desplaz, n, l) != n) return(false);
   if(CopyClose(_Symbol, _Period, desplaz, n, c) != n) return(false);

   double suma = 0.0;
   for(int k = 1; k < n; k++)
     {
      double previo = c[k - 1];
      suma += MathMax(h[k] - l[k],
                      MathMax(MathAbs(h[k] - previo), MathAbs(l[k] - previo)));
     }
   salida = suma / periodo;
   return(true);
  }

bool MinBajos(const int desplaz, const int periodo, double &salida)
  {
   double l[];
   if(CopyLow(_Symbol, _Period, desplaz, periodo, l) != periodo) return(false);
   salida = l[ArrayMinimum(l)];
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

   // --- 1) resolver la cola ANTES de mirar la entrada de esta barra -------
   bool salida = false;
   for(int i = 0; i < MAX_PENDIENTES; i++)
     {
      if(!pend_viva[i]) continue;
      pend_restantes[i]--;

      if(cierre > pend_target_high[i] || pend_restantes[i] <= 0)
        {
         salida = true;
         pend_viva[i] = false;
        }
     }

   // --- 2) entrada cruda ---------------------------------------------------
   double tr_actual, atr_previo, min_previo;
   bool hay_tr  = TrDe(1, tr_actual);
   // Desplazados: EXCLUYEN la barra que decide, empiezan en la 2.
   bool hay_atr = MediaTr(2, InpAtrN, atr_previo) && atr_previo != 0.0;
   bool hay_min = MinBajos(2, InpAtrN, min_previo);

   double apertura = iOpen(_Symbol, _Period, 1);
   double minimo   = iLow(_Symbol, _Period, 1);
   double maximo   = iHigh(_Symbol, _Period, 1);

   bool expansion = hay_tr && hay_atr && (tr_actual / atr_previo) > InpExpMult;
   bool bajista   = apertura != 0.0 && cierre < apertura;
   // `~new_low_made`: sin minimo previo la condicion es falsa y su negacion
   // verdadera, igual que en pandas tras `.astype(bool)`.
   bool hizo_minimo = hay_min && minimo <= min_previo;

   bool entrada = expansion && bajista && !hizo_minimo && hay_atr;

   if(entrada)
      for(int i = 0; i < MAX_PENDIENTES; i++)
         if(!pend_viva[i])
           {
            pend_viva[i]        = true;
            pend_target_high[i] = maximo;    // el maximo de ESTA barra
            pend_restantes[i]   = InpHoldBars;
            break;
           }

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
