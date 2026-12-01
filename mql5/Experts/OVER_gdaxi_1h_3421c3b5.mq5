//+------------------------------------------------------------------+
//| OVER_gdaxi_1h_3421c3b5.mq5                                       |
//| Prima overnight del gdaxi con filtro de calma: compra la barra   |
//| de la hora de cierre de contado solo si la sesion ANTERIOR fue   |
//| mas estrecha y menos activa de lo habitual, y suelta en la barra |
//| de la hora de apertura europea.                                  |
//|                                                                  |
//| LA SALIDA ES CRUDA Y SE EMITE TODOS LOS DIAS                     |
//|   `exits = es_apertura_europea`, sin estado: 2.090 salidas para  |
//|   576 entradas segun el `.md`. No hay maquina de estados en el   |
//|   fuente, asi que el port no lleva ninguna y no necesita         |
//|   Calentar(): todo se recalcula hacia atras en cada barra.       |
//|                                                                  |
//| LA SESION ES EL DIA NATURAL ENTERO, NO UN TRAMO HORARIO          |
//|   `groupby(df.index.normalize())` agrega TODAS las barras de la  |
//|   fecha: maximo, minimo y suma de volumen de tics. Las horas     |
//|   hora_apertura / hora_cierre solo eligen la barra que dispara,  |
//|   no recortan la sesion.                                         |
//|                                                                  |
//| SON LOS n_calma DIAS DEL INDICE ANTERIORES AL ACTUAL             |
//|   `daily.shift(1).rolling(n_calma, min_periods=n_calma).mean()`  |
//|   en la posicion del dia D promedia los dias D-1 ... D-n_calma   |
//|   de la serie diaria, y `rango_sesion_prev` es el dia D-1. Son   |
//|   posiciones del indice, no dias de calendario: un fin de semana |
//|   sin barras simplemente no ocupa sitio.                         |
//|                                                                  |
//| EL DIA MAS VIEJO DEL RECORRIDO HAY QUE VOLCARLO A MANO           |
//|   El bucle hacia atras cierra un dia cuando ve una barra del dia |
//|   anterior. Al agotarse la historia esa barra no existe, asi que |
//|   el dia mas viejo quedaria sin contar y la ventana tendria un   |
//|   dia de menos (le paso a OVER_sp500_1h_eda1085a con su primera  |
//|   operacion). Se vuelca al salir por falta de historia, y solo   |
//|   entonces: si el bucle salio por tener ya n_calma dias, el que  |
//|   se estaba acumulando esta incompleto.                          |
//|                                                                  |
//| Sin conflictos en el `.md` (0); la guarda va igual.              |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpNCalma       = 22;                  // n_calma
input double   InpCalmaMult    = 0.7191366152678015;  // calma_mult
input double   InpVolMult      = 1.3953175037453793;  // vol_mult
input int      InpHoraApertura = 9;                   // hora_apertura
input int      InpHoraCierre   = 16;                  // hora_cierre
input string   InpSalida       = "trades_mt5.csv";
input datetime InpDesde        = D'2018.01.01';
input datetime InpHasta        = D'2026.05.09';

#define TOPE_BUSQUEDA 4000

CTesisArnes arnes;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Senal de entrada en la barra cerrada `desp`.
bool EntradaEn(const int desp)
  {
   datetime t = iTime(_Symbol, _Period, desp);
   if(t == 0)
      return(false);
   MqlDateTime st;
   TimeToStruct(t, st);
   if(st.hour != InpHoraCierre)
      return(false);
   if(InpNCalma < 1)
      return(false);

   double rangos[], vols[];
   ArrayResize(rangos, InpNCalma);
   ArrayResize(vols,   InpNCalma);
   int ndias = 0;

   double dh = TESIS_VACIO, dl = TESIS_VACIO, dv = 0.0;   // dia en curso
   bool acumulando  = false;                               // aun en el dia actual
   bool fin_historia = false;
   long dia_cur = (long)t / 86400;

   for(int j = desp; j <= desp + TOPE_BUSQUEDA; j++)
     {
      datetime tj = iTime(_Symbol, _Period, j);
      if(tj == 0) { fin_historia = true; break; }
      long dj = (long)tj / 86400;
      if(dj != dia_cur)
        {
         if(acumulando)
           {
            rangos[ndias] = (EsVacio(dh) || EsVacio(dl)) ? TESIS_VACIO : (dh - dl);
            vols[ndias]   = dv;
            ndias++;
            if(ndias >= InpNCalma)
               break;
           }
         dia_cur    = dj;
         dh         = TESIS_VACIO;
         dl         = TESIS_VACIO;
         dv         = 0.0;
         acumulando = true;          // a partir del primer cambio, el dia previo
        }
      if(acumulando)
        {
         double hj = iHigh(_Symbol, _Period, j);
         double lj = iLow(_Symbol,  _Period, j);
         if(EsVacio(dh) || hj > dh) dh = hj;
         if(EsVacio(dl) || lj < dl) dl = lj;
         dv += (double)iTickVolume(_Symbol, _Period, j);
        }
     }

   //--- Ver la cabecera: el dia mas viejo solo se vuelca si el recorrido
   //--- termino por falta de historia, porque entonces esta completo.
   if(fin_historia && acumulando && ndias < InpNCalma)
     {
      rangos[ndias] = (EsVacio(dh) || EsVacio(dl)) ? TESIS_VACIO : (dh - dl);
      vols[ndias]   = dv;
      ndias++;
     }

   if(ndias < InpNCalma)
      return(false);

   double sr = 0.0, sv = 0.0;
   for(int q = 0; q < InpNCalma; q++)
     {
      if(EsVacio(rangos[q]))
         return(false);              // un NaN anula la media
      sr += rangos[q];
      sv += vols[q];
     }
   double media_rango = sr / InpNCalma;
   double media_vol   = sv / InpNCalma;

   //--- rangos[0] / vols[0] son el dia D-1: el `shift(1)` de la serie diaria.
   return((rangos[0] < InpCalmaMult * media_rango)
          && (vols[0] < InpVolMult * media_vol));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   datetime t = iTime(_Symbol, _Period, 1);
   if(t == 0)
      return;
   MqlDateTime st;
   TimeToStruct(t, st);

   bool entrada = EntradaEn(1);
   bool salida  = (st.hour == InpHoraApertura);

   //--- Conflicto: 0 barras segun el .md. El motor ignoraria las dos.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
