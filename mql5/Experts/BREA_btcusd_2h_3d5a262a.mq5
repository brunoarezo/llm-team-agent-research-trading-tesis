//+------------------------------------------------------------------+
//| BREA_btcusd_2h_3d5a262a.mq5                                      |
//| Ruptura de maximos de N barras en btcusd 2h confirmada por       |
//| actividad de tics; suelta por ruptura del minimo de exit_n       |
//| barras o por hold_max barras de tenencia.                        |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 7 VECES                      |
//|   El fuente devuelve "entries" CRUDO (breakout & vol_confirm,    |
//|   sin filtrar por posicion) y calcula "exits" en un bucle aparte |
//|   que lleva su propio in_position/bars_in_trade. Las dos series  |
//|   son independientes, asi que coinciden en 7 barras sobre unas   |
//|   240 operaciones: si el port gatillara la entrada solo cuando   |
//|   el propio estado esta plano, esas 7 desaparecerian y el        |
//|   conteo de conflictos no cuadraria con el .md.                  |
//|                                                                  |
//| EL CANAL DE ENTRADA ES DE HIGH, EL DE SALIDA ES DE LOW           |
//|   prior_high = high.shift(1).rolling(donchian_n).max();         |
//|   prior_low = low.shift(1).rolling(exit_n).min(). Las dos        |
//|   ventanas terminan en desp+1, nunca incluyen la barra que       |
//|   decide.                                                        |
//|                                                                  |
//| EL ESTADO SE CALIENTA sobre la historia anterior al arranque     |
//| desplazado del tester, acotada a InpDesde y sin operar.          |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 26;                   // donchian_n
input int      InpVolN      = 20;                   // vol_n
input double   InpVolMult   = 1.470605351702821;    // vol_mult
input int      InpExitN     = 14;                   // exit_n
input int      InpHoldMax   = 28;                   // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxAltosEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double h[];
   if(CopyHigh(_Symbol, _Period, desp, n, h) != n) return(false);
   salida = h[ArrayMaximum(h)];
   return(true);
  }
bool MinBajosEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double l[];
   if(CopyLow(_Symbol, _Period, desp, n, l) != n) return(false);
   salida = l[ArrayMinimum(l)];
   return(true);
  }
bool MediaVolumenEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desp, n, v) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += (double)v[k];
   salida = s / n;
   return(true);
  }

//+------------------------------------------------------------------+
//| Evalua la barra cerrada `desp`. Entrada CRUDA (no la filtra la   |
//| posicion); la salida sale de una simulacion propia que replica   |
//| el bucle in_position/bars_in_trade del fuente.                   |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double priorHigh = 0.0;
   bool hayHigh = MaxAltosEn(desp + 1, InpDonchianN, priorHigh);

   double priorLow = 0.0;
   bool hayLow = MinBajosEn(desp + 1, InpExitN, priorLow);

   double volAvg = 0.0;
   bool hayVolAvg = MediaVolumenEn(desp + 1, InpVolN, volAvg);

   long vol1arr[];
   bool hayVol1 = (CopyTickVolume(_Symbol, _Period, desp, 1, vol1arr) == 1);
   double vol1 = hayVol1 ? (double)vol1arr[0] : 0.0;

   bool breakout   = hayHigh && (c1 > priorHigh);
   bool volConfirm = hayVolAvg && hayVol1 && (vol1 > InpVolMult * volAvg);

   entrada = breakout && volConfirm;    // cruda, no gateada por posicion

   if(g_en_pos)
     {
      g_barras++;
      bool rx = hayLow && (c1 < priorLow);
      if(rx || g_barras >= InpHoldMax)
        {
         salida = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
   else
     {
      if(entrada)
        {
         g_en_pos = true;
         g_barras = 0;
        }
     }
   return(true);
  }

void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t == 0 || t < InpDesde) continue;
      bool e, s;
      if(EvaluarBarra(desp, e, s)) repasadas++;
     }
   Print("BREA_3d5a262a: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
         g_en_pos, ", barras ", g_barras, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_caliente)
     {
      Calentar();
      g_caliente = true;
     }

   bool entrada = false, salida = false;
   if(!EvaluarBarra(1, entrada, salida))
      return;

   //--- Conflicto: 7 barras segun el .md. El motor ignora las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
