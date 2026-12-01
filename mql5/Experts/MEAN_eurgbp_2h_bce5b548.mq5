//+------------------------------------------------------------------+
//| MEAN_eurgbp_2h_bce5b548.mq5                                      |
//| Reversion al ancla en EURGBP 2h, en logaritmos: compra cuando el |
//| z contra la media de vent_ancla barras cae a -z_entrada con una  |
//| barra bajista que cierra en su tercio inferior, solo si el precio|
//| sigue dentro de banda_regimen sigmas de su media larga; suelta   |
//| con z >= -0,3, z <= -4 o a max_barras barras.                    |
//|                                                                  |
//| LAS VENTANAS TERMINAN EN LA BARRA ANTERIOR                       |
//|   ancla, sigma, media_regimen y sigma_regimen son rolling(n) con |
//|   .shift(1): ventana desp+1 .. desp+n, sobre log(close). El z y  |
//|   la distancia de regimen usan el log del cierre de la barra que |
//|   decide. sigma es la std de pandas (ddof = 1).                  |
//|                                                                  |
//| "RESIDUO FRESCO" ES LA BARRA QUE DECIDE                          |
//|   ret_barra = pct_change() < 0 y (close - low) / (high - low)    |
//|   <= 1/3; rango cero da NaN y la entrada es falsa.               |
//|                                                                  |
//| LA SALIDA MIRA EL z SOLO SI NO ES NaN; el plazo cuenta aparte.   |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES                      |
//|   if / else: el estado del fuente es el del motor. La guarda     |
//|   queda por regla.                                               |
//|                                                                  |
//| EL ESTADO SE CALIENTA: en_posicion bloquea entradas; Calentar()  |
//| repasa la historia previa al arranque desplazado, sin operar.    |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"
#property strict

#include <TesisArnes.mqh>

input int      InpVentAncla    = 430;                  // vent_ancla
input double   InpZEntrada     = 1.8266060802047106;   // z_entrada
input int      InpVentRegimen  = 1467;                 // vent_regimen
input double   InpBandaRegimen = 4.632001245975347;    // banda_regimen
input int      InpMaxBarras    = 11;                   // max_barras
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

// Constantes internas del fuente (_Z_SALIDA, _Z_STOP).
#define Z_SALIDA 0.3
#define Z_STOP   4.0

CTesisArnes arnes;

bool g_en_pos   = false;
int  g_barras   = 0;
bool g_caliente = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Media y std (ddof = 1) de log(close) en desp+1 .. desp+n.
bool MediaStdLog(const int desp, const int n, double &media, double &sd)
  {
   if(n < 2) return(false);
   double c[];
   if(CopyClose(_Symbol, _Period, desp + 1, n, c) != n) return(false);
   double s = 0.0;
   for(int k = 0; k < n; k++)
     {
      if(c[k] <= 0.0) return(false);
      c[k] = MathLog(c[k]);
      s += c[k];
     }
   media = s / n;
   double v = 0.0;
   for(int k = 0; k < n; k++) v += (c[k] - media) * (c[k] - media);
   sd = MathSqrt(v / (n - 1));
   return(true);
  }

//--- z del fuente en la barra `desp`.
bool Z(const int desp, double &z)
  {
   double c = iClose(_Symbol, _Period, desp);
   if(c <= 0.0) return(false);
   double ancla, sigma;
   if(!MediaStdLog(desp, InpVentAncla, ancla, sigma)) return(false);
   if(sigma == 0.0) return(false);
   z = (MathLog(c) - ancla) / sigma;
   return(true);
  }

bool CondicionEntrada(const int desp)
  {
   double c  = iClose(_Symbol, _Period, desp);
   double c1 = iClose(_Symbol, _Period, desp + 1);
   double h  = iHigh(_Symbol, _Period, desp);
   double l  = iLow(_Symbol, _Period, desp);
   if(c <= 0.0 || c1 <= 0.0) return(false);

   //--- Residuo fresco: barra bajista con cierre en su tercio inferior.
   if(!((c / c1 - 1.0) < 0.0)) return(false);
   double rango = h - l;
   if(rango == 0.0) return(false);
   if(!((c - l) / rango <= (1.0 / 3.0))) return(false);

   double z;
   if(!Z(desp, z)) return(false);
   if(!(z <= -InpZEntrada)) return(false);

   double media_r, sigma_r;
   if(!MediaStdLog(desp, InpVentRegimen, media_r, sigma_r)) return(false);
   if(sigma_r == 0.0) return(false);
   double dist = MathAbs(MathLog(c) - media_r) / sigma_r;
   return(dist <= InpBandaRegimen);
  }

bool EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false; salida = false;
   if(iClose(_Symbol, _Period, desp) <= 0.0) return(false);

   if(!g_en_pos)
     {
      if(CondicionEntrada(desp))
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
   else
     {
      g_barras++;
      bool sale = false;
      double z;
      if(Z(desp, z))
        {
         if(z >= -Z_SALIDA)     sale = true;
         else if(z <= -Z_STOP)  sale = true;
        }
      if(g_barras >= InpMaxBarras) sale = true;
      if(sale)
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
   Print("MEAN_bce5b548: calentamiento sobre ", repasadas, " barras previas (en posicion: ", g_en_pos, ")");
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

   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
