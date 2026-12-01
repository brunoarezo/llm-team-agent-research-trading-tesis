//+------------------------------------------------------------------+
//| INTR_usdchf_1h_032efbf9.mq5                                      |
//| Port de "Compra del retroceso del franco frente al dolar en la   |
//| ventana de baja actividad".                                       |
//|                                                                  |
//| Fuente: decisions/0059 (las dos etapas) y 0061 (solo-largo).     |
//|                                                                  |
//| LA VENTANA CRUZA LA MEDIANOCHE                                    |
//|   hora_ini 23 > hora_fin 3, asi que el fuente usa la rama OR:     |
//|   hora >= 23 O hora < 3. Son las horas 23, 0, 1 y 2. Con la rama  |
//|   AND no entraria nunca.                                          |
//|                                                                  |
//| EL UMBRAL DE ACTIVIDAD ES UNA MEDIANA, NO UNA MEDIA               |
//|   rolling(10).median().shift(1). Con diez valores pandas          |
//|   promedia los dos centrales. Una media daria otro umbral en toda |
//|   barra con un pico de volumen, que es justo lo que el filtro     |
//|   quiere excluir.                                                 |
//|                                                                  |
//| EL PRECIO DE REFERENCIA ES EL CIERRE DE LA BARRA QUE ABRIO LA     |
//| VENTANA, no el de la barra actual ni el de las 23:00 de reloj:    |
//|   es la primera barra de la instancia en curso, y se propaga.     |
//|                                                                  |
//| EL MAXIMO ES EL DE LAS BARRAS ANTERIORES DE ESTA MISMA VENTANA    |
//|   cummax por grupo y shift(1) DENTRO del grupo: en la primera     |
//|   barra de la ventana es NaN y la salida por objetivo no dispara. |
//|                                                                  |
//| ENTRADAS Y SALIDAS SON MASCARAS PURAS                             |
//|   El fuente no lleva maquina de estados: quien ignora una entrada |
//|   con posicion abierta es el motor, y aqui el arnes.              |
//+------------------------------------------------------------------+
#property copyright "Tesis TeamAgentIA"
#property version   "1.00"

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpHoraIni      = 23;                  // arranque de la ventana
input int      InpHoraFin      = 3;                   // fin de la ventana
input int      InpNAct         = 10;                  // ventana de la mediana
input double   InpMultAct      = 1.0359330895999053;  // veces la mediana
input double   InpDesplMaxPips = 39.99101996926619;   // retroceso maximo en pips
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

// El fuente fija el pip en 1e-4 para todos los pares, tambien para los que
// cotizan a cinco decimales. Cambiarlo aqui alteraria el filtro de desplazamiento.
#define PIP 0.0001
// Tope del barrido hacia atras. La ventana dura cuatro horas y entre dos hay
// veinte, asi que la marca nunca queda a mas de un dia.
#define TOPE_BARRIDO 200

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int HoraDe(const int desplaz)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desplaz), st);
   return(st.hour);
  }

bool EnVentanaHoraria(const int desplaz)
  {
   int h = HoraDe(desplaz);
   if(InpHoraIni < InpHoraFin)
      return(h >= InpHoraIni && h < InpHoraFin);
   return(h >= InpHoraIni || h < InpHoraFin);   // cruza la medianoche
  }

//+------------------------------------------------------------------+
//| Mediana del volumen de tics de las `InpNAct` barras que TERMINAN  |
//| en `desplaz`. Con n par, pandas promedia los dos centrales.       |
//+------------------------------------------------------------------+
bool MedianaVolumen(const int desplaz, double &salida)
  {
   long v[];
   if(CopyTickVolume(_Symbol, _Period, desplaz, InpNAct, v) != InpNAct)
      return(false);
   double d[];
   ArrayResize(d, InpNAct);
   for(int i = 0; i < InpNAct; i++) d[i] = (double)v[i];
   ArraySort(d);
   int n = InpNAct;
   salida = (n % 2 == 1) ? d[n / 2] : 0.5 * (d[n / 2 - 1] + d[n / 2]);
   return(true);
  }

//+------------------------------------------------------------------+
//| Desplazamiento de la barra que abrio la ventana en curso: la mas  |
//| reciente que esta dentro y cuya anterior estaba fuera.            |
//+------------------------------------------------------------------+
int MarcaDeVentana(const int desde)
  {
   for(int k = desde; k < desde + TOPE_BARRIDO; k++)
     {
      if(iTime(_Symbol, _Period, k + 1) == 0)
         return(-1);
      if(EnVentanaHoraria(k) && !EnVentanaHoraria(k + 1))
         return(k);
     }
   return(-1);
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double cierre = iClose(_Symbol, _Period, 1);
   if(cierre == 0.0)
      return;

   bool dentro       = EnVentanaHoraria(1);
   bool dentro_previa = EnVentanaHoraria(2);

   // --- entrada -------------------------------------------------------
   bool entrada = false;
   if(dentro)
     {
      double mediana;
      // `.shift(1)`: la mediana no incluye la barra que decide.
      bool hay_mediana = MedianaVolumen(2, mediana);
      int marca = MarcaDeVentana(1);
      if(hay_mediana && marca >= 0)
        {
         double referencia = iClose(_Symbol, _Period, marca);
         double volumen = (double)iTickVolume(_Symbol, _Period, 1);
         bool baja_actividad = volumen < (InpMultAct * mediana);
         bool retroceso      = cierre < referencia;
         bool dentro_despl   = (referencia - cierre) < (InpDesplMaxPips * PIP);
         entrada = baja_actividad && retroceso && dentro_despl;
        }
     }

   // --- salidas: reloj y objetivo, ambas mascaras ----------------------
   bool salida_reloj = (!dentro) && dentro_previa;

   bool salida_objetivo = false;
   if(dentro)
     {
      int marca = MarcaDeVentana(1);
      // El maximo de las barras EN VENTANA anteriores a esta, dentro del
      // mismo grupo. En la barra de la marca no hay ninguna: NaN, no dispara.
      if(marca > 1)
        {
         double maximo = 0.0;
         bool hay = false;
         for(int k = 2; k <= marca; k++)
           {
            if(!EnVentanaHoraria(k)) continue;
            double h = iHigh(_Symbol, _Period, k);
            if(!hay || h > maximo) { maximo = h; hay = true; }
           }
         salida_objetivo = hay && cierre > maximo;
        }
     }

   bool salida = salida_reloj || salida_objetivo;

   if(entrada && salida)
      return;

   if(arnes.Abierto() && salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && entrada)
      arnes.AbrirLargo();
  }
