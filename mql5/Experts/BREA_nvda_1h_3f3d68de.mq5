//+------------------------------------------------------------------+
//| BREA_nvda_1h_3f3d68de.mq5                                        |
//| Continuacion tras ruptura de maximos de swing en NVDA 1h con     |
//| volumen confirmante y filtro de tendencia larga; suelta por      |
//| ruptura del minimo de exit_n barras o por hold_max barras.       |
//|                                                                  |
//| ENTRADA Y SALIDA SALEN DEL MISMO BUCLE, LAS DOS GATEADAS         |
//|   A diferencia de los BREA_btcusd_* de esta tanda, aqui el       |
//|   fuente llena "entries_out" y "exits_out" DENTRO del bucle de   |
//|   in_position/bars_held: solo hay entrada si no se estaba en     |
//|   posicion, y solo hay salida si se estaba. El port replica esa  |
//|   maquina de estados tal cual (no se devuelve la condicion cruda |
//|   sin filtrar).                                                  |
//|                                                                  |
//| avg_volume_40 USA UNA VENTANA FIJA DE 40, NO UN PARAMETRO         |
//|   volume.shift(1).rolling(40).mean(): el 40 es una constante del |
//|   fuente, no uno de los PARAM_SPACE.                              |
//|                                                                  |
//| EL VOLUMEN ES DE TICS (CopyTickVolume).                          |
//|                                                                  |
//| EL ESTADO SE CALIENTA sobre la historia anterior al arranque     |
//| desplazado del tester, acotada a InpDesde y sin operar.          |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpDonchianN = 13;                    // donchian_n
input double   InpVolMult   = 1.1587100547559774;    // vol_mult
input int      InpSmaN      = 91;                    // sma_n
input int      InpExitN     = 13;                    // exit_n
input int      InpHoldMax   = 28;                    // hold_max
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

#define VENTANA_VOL_FIJA 40

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }
bool MinCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   salida = c[ArrayMinimum(c)];
   return(true);
  }
bool MediaCierresEn(const int desp, const int n, double &salida)
  {
   if(n < 1) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++) s += c[k];
   salida = s / n;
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
//| Evalua la barra cerrada `desp` y avanza la maquina de estados    |
//| del fuente: entrada y salida salen GATEADAS por la posicion.     |
//+------------------------------------------------------------------+
bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;

   double c1 = iClose(_Symbol, _Period, desp);
   if(c1 <= 0.0) return(false);

   double priorHigh = 0.0;
   bool hayHigh = MaxCierresEn(desp + 1, InpDonchianN, priorHigh);

   double priorLow = 0.0;
   bool hayLow = MinCierresEn(desp + 1, InpExitN, priorLow);

   double volAvg40 = 0.0;
   bool hayVolAvg = MediaVolumenEn(desp + 1, VENTANA_VOL_FIJA, volAvg40);

   double smaLong = 0.0;
   bool haySma = MediaCierresEn(desp + 1, InpSmaN, smaLong);

   long vol1arr[];
   bool hayVol1 = (CopyTickVolume(_Symbol, _Period, desp, 1, vol1arr) == 1);
   double vol1 = hayVol1 ? (double)vol1arr[0] : 0.0;

   bool breakout      = hayHigh && (c1 > priorHigh);
   bool volumeConfirm = hayVolAvg && hayVol1 && (volAvg40 > 0.0) && ((vol1 / volAvg40) >= InpVolMult);
   bool trendFilter   = haySma && (c1 > smaLong);

   bool entrada_cruda = breakout && volumeConfirm && trendFilter;
   bool exit_cruda     = hayLow && (c1 < priorLow);

   if(!g_en_pos)
     {
      if(entrada_cruda)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      if(exit_cruda || g_barras >= InpHoldMax)
        {
         salida   = true;
         g_en_pos = false;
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
   Print("BREA_3f3d68de: calentamiento sobre ", repasadas, " barras previas (en posicion: ",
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
