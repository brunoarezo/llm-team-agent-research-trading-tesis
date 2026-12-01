//+------------------------------------------------------------------+
//| TREN_ndx_4h_2d472566.mq5                                         |
//| Compra del retroceso del ndx en 4h: entra cuando el precio sigue |
//| por encima de la media larga pero perfora la banda inferior de   |
//| la media corta, y sale al recuperar esa media o por plazo.       |
//|                                                                  |
//| EL "FLANCO" DEL FUENTE NO FILTRA NADA EN pandas 3                |
//|   `condicion & ~condicion.shift(1).fillna(False)`: el shift deja |
//|   la serie en dtype object, `~` sobre object devuelve enteros    |
//|   (-1 y -2) y el `&` los coerciona a verdadero, asi que          |
//|   entradas_raw ES condicion_retroceso entera, no su flanco de    |
//|   subida. Comprobado con la pandas del repo (3.0.5):             |
//|   [T,T,F,T,T] & ~shift devuelve [T,T,F,T,T]. Se porta lo que el  |
//|   motor ejecuto, no lo que el fuente queria: aqui la condicion   |
//|   CRUDA. (Con el flanco de verdad, MEAN_ndx_4h_2cb65e65 daba     |
//|   89,55% de salidas y 100% sin el.)                              |
//|                                                                  |
//|   Da igual para las operaciones ejecutadas -la maquina de        |
//|   estados solo mira la entrada estando fuera, y tras una entrada |
//|   siempre hay una salida antes- pero se deja escrito porque es   |
//|   la trampa que hizo fallar ports de la tanda anterior.          |
//|                                                                  |
//| LA BANDA ES SOBRE EL PRECIO, NO SOBRE LOS RETORNOS               |
//|   `media_corta - k * close.rolling(ma_corta).std()`, desviacion  |
//|   muestral (ddof = 1) del CIERRE, misma ventana que la media.    |
//|                                                                  |
//| LA SALIDA POR MEDIA EXIGE MEDIA CONOCIDA, LA DE PLAZO NO         |
//|   `media_ok = not isnan(...)`: sin media corta no se sale por    |
//|   recuperacion, pero el contador de barras sigue corriendo y     |
//|   hold_max puede cerrar igual. La primera salida posible es la   |
//|   barra siguiente a la entrada (if/else), de ahi los 0           |
//|   conflictos del `.md`.                                          |
//|                                                                  |
//| EL ESTADO SE CALIENTA CON LA HISTORIA ANTERIOR AL ARRANQUE       |
//|   El tester adelanta el arranque ~100 barras sin disparar        |
//|   OnTick. Calentar() repasa por EvaluarBarra las barras de       |
//|   [InpDesde, barra 1) sin operar; se acota a InpDesde porque en  |
//|   la etapa 2 el broker tiene historia anterior al parquet.       |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>
#include <TesisIndicadores.mqh>

input int      InpMaLarga = 270;                  // ma_larga
input int      InpMaCorta = 35;                   // ma_corta
input double   InpK       = 1.0486114904306616;   // k
input int      InpHoldMax = 8;                    // hold_max
input string   InpSalida  = "trades_mt5.csv";
input datetime InpDesde   = D'2018.01.01';
input datetime InpHasta   = D'2026.05.09';

CTesisArnes arnes;

bool g_en_pos    = false;
int  g_barras    = 0;
bool g_calentado = false;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

//--- Senales crudas de la barra cerrada `desp`. `hay_media` distingue la
//--- media corta desconocida (NaN) de la conocida pero no superada.
void Crudas(const int desp, bool &entrada_raw, bool &sobre_media, bool &hay_media)
  {
   entrada_raw = false;
   sobre_media = false;
   hay_media   = false;

   int total = (InpMaLarga > InpMaCorta) ? InpMaLarga : InpMaCorta;
   double c[];
   if(CopyClose(_Symbol, _Period, desp, total, c) != total)
     {
      //--- Sin la larga puede haber corta igualmente: se pide aparte.
      double cc[];
      if(CopyClose(_Symbol, _Period, desp, InpMaCorta, cc) != InpMaCorta)
         return;
      double s = 0.0;
      for(int i = 0; i < InpMaCorta; i++)
         s += cc[i];
      double mc = s / InpMaCorta;
      hay_media   = true;
      sobre_media = (cc[InpMaCorta - 1] > mc);
      return;
     }

   int idx = total - 1;
   double cierre = c[idx];
   if(cierre <= 0.0)
      return;

   double suma = 0.0;
   for(int i = idx - InpMaLarga + 1; i <= idx; i++)
      suma += c[i];
   double media_larga = suma / InpMaLarga;

   suma = 0.0;
   for(int i = idx - InpMaCorta + 1; i <= idx; i++)
      suma += c[i];
   double media_corta = suma / InpMaCorta;

   double acum = 0.0;
   for(int i = idx - InpMaCorta + 1; i <= idx; i++)
     {
      double d = c[i] - media_corta;
      acum += d * d;
     }
   double desviacion = MathSqrt(acum / (InpMaCorta - 1));
   double banda_inferior = media_corta - InpK * desviacion;

   hay_media   = true;
   sobre_media = (cierre > media_corta);
   //--- entradas_raw = condicion_retroceso: ver la cabecera, el flanco
   //--- del fuente no filtra en pandas 3.
   entrada_raw = (cierre > media_larga) && (cierre < banda_inferior);
  }

//--- Una barra del bucle del fuente. Misma funcion en calentamiento y OnTick.
void EvaluarBarra(const int desp, bool &entrada, bool &salida)
  {
   entrada = false;
   salida  = false;

   bool entrada_raw = false, sobre_media = false, hay_media = false;
   Crudas(desp, entrada_raw, sobre_media, hay_media);

   if(g_en_pos)
     {
      g_barras++;
      bool por_media  = hay_media && sobre_media;
      bool por_tiempo = (g_barras >= InpHoldMax);
      if(por_media || por_tiempo)
        {
         salida   = true;
         g_en_pos = false;
         g_barras = 0;
        }
     }
   else
     {
      if(entrada_raw)
        {
         entrada  = true;
         g_en_pos = true;
         g_barras = 0;
        }
     }
  }

//--- Barras cerradas de [InpDesde, barra 1), de la mas vieja a la mas
//--- nueva, solo para formar el estado: aqui no se opera.
void Calentar(void)
  {
   int total = Bars(_Symbol, _Period);
   int repasadas = 0;
   for(int desp = total - 1; desp >= 2; desp--)
     {
      datetime t = iTime(_Symbol, _Period, desp);
      if(t <= 0 || t < InpDesde)
         continue;
      bool e = false, s = false;
      EvaluarBarra(desp, e, s);
      repasadas++;
     }
   Print("TREN_2d472566: calentamiento sobre ", repasadas, " barras previas (dentro=",
         g_en_pos, ")");
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   if(!g_calentado)
     {
      Calentar();
      g_calentado = true;
     }

   bool entrada = false, salida = false;
   EvaluarBarra(1, entrada, salida);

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
