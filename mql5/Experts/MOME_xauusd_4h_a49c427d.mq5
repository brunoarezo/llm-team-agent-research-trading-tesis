//+------------------------------------------------------------------+
//| MOME_xauusd_4h_a49c427d.mq5                                      |
//| Port de "Momentum de ruptura de maximo de N barras en el oro     |
//| evaluado en cada barra con salida por trailing de minimo".        |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| EL ESTADO DEL FUENTE NO ES "HAY POSICION ABIERTA"                |
//|   El fuente recorre las barras con su propio `in_position` y     |
//|   emite `entries` y `exits` a partir de EL, no del motor. El     |
//|   motor recibe esas mascaras ya construidas y decide aparte.      |
//|                                                                  |
//|   Asi que el port lleva su propia `siguiendo`, replicando ese    |
//|   recorrido, y el arnes solo ejecuta lo que la maquina emite.    |
//|   Preguntarle al arnes si hay posicion seria otra estrategia.     |
//|                                                                  |
//| ENTRADA Y SALIDA NUNCA CAEN EN LA MISMA BARRA                     |
//|   El bucle es un if/else: o se evalua la entrada o se evalua la  |
//|   salida, nunca las dos. Por eso este port no necesita la regla  |
//|   de "si coinciden, no hacer nada" que llevan los vectorizados.   |
//|                                                                  |
//| EL CONTADOR EMPIEZA EN CERO EN LA BARRA DE ENTRADA                |
//|   `bars_in_trade = 0` al entrar, y se incrementa en la barra     |
//|   SIGUIENTE. La salida por tiempo cae `hold_max` barras despues  |
//|   de la entrada, no `hold_max - 1`.                               |
//|                                                                  |
//| LOS CANALES SON DE CIERRES Y LLEVAN shift(1); LA MEDIA NO        |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNBreak  = 10;    // canal de ruptura (n_break)
input int      InpNFiltro = 23;    // media del filtro (n_filtro)
input int      InpNSalida = 11;    // canal de salida (n_salida)
input int      InpHoldMax = 200;   // tope de barras en posicion (hold_max)
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

// La maquina de estados del fuente, no la del motor.
bool siguiendo     = false;
int  barras_dentro = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

bool MaxCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMaximum(c)];
   return(true);
  }

bool MinCierres(const int desplaz, const int periodo, double &salida)
  {
   double c[];
   if(CopyClose(_Symbol, _Period, desplaz, periodo, c) != periodo) return(false);
   salida = c[ArrayMinimum(c)];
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

   double canal_alto, canal_bajo, ma;
   // Los canales EXCLUYEN la barra que decide: empiezan en la 2.
   bool hay_alto = MaxCierres(2, InpNBreak, canal_alto);
   bool hay_bajo = MinCierres(2, InpNSalida, canal_bajo);
   // La media la INCLUYE: empieza en la 1.
   bool hay_ma   = MediaCierres(1, InpNFiltro, ma);

   // `entries_raw = (close > donchian_high) & (close > ma_filtro)`
   bool entrada_cruda = hay_alto && hay_ma && cierre > canal_alto && cierre > ma;
   // `exit_trailing = close < donchian_low_exit`
   bool salida_canal  = hay_bajo && cierre < canal_bajo;

   bool entrada = false, salida = false;

   if(!siguiendo)
     {
      if(entrada_cruda)
        {
         entrada = true;
         siguiendo = true;
         barras_dentro = 0;
        }
     }
   else
     {
      barras_dentro++;
      if(salida_canal || barras_dentro >= InpHoldMax)
        {
         salida = true;
         siguiendo = false;
         barras_dentro = 0;
        }
     }

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
//+------------------------------------------------------------------+
