//+------------------------------------------------------------------+
//| ReplaySenales.mq5                                                |
//| Control de calibracion: ejecuta las senales YA calculadas por    |
//| Python, sin recalcular nada.                                     |
//|                                                                  |
//| Fuente: decisions/0059.                                          |
//|                                                                  |
//| PARA QUE SIRVE                                                   |
//|   Separa los dos origenes de error. Un EA que solo repite las    |
//|   senales de Python DEBE dar match perfecto. Si no lo da, el     |
//|   problema esta en el arnes, en la siembra o en el modelo de     |
//|   ejecucion, y NO en la traduccion de la logica.                 |
//|                                                                  |
//|   Arreglarlo aca evita depurar tres ports distintos contra el    |
//|   mismo defecto. Por eso el paso 0 del procedimiento es este, y  |
//|   no se escribe ningun port hasta que da match exacto.           |
//|                                                                  |
//|   Esto es un CONTROL, no un entregable: no prueba nada sobre si  |
//|   la estrategia es implementable en MQL5. Es un replay.          |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input string   InpSenales  = "senales.csv";      // CSV en Common/Files
input string   InpSalida   = "trades_mt5.csv";   // se escribe en Common/Files
input datetime InpDesde    = D'2018.01.01';      // corte que fija universe.py
input datetime InpHasta    = D'2022.03.01';      // idem; NO se recalcula aca

CTesisArnes    arnes;
datetime       entradas[];
datetime       salidas[];

//+------------------------------------------------------------------+
int OnInit()
  {
   if(!LeerSenales(InpSenales))
     {
      Print("ReplaySenales: no se pudieron leer las senales");
      return(INIT_FAILED);
     }
   arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida);
   PrintFormat("ReplaySenales: %d entradas y %d salidas cargadas",
               ArraySize(entradas), ArraySize(salidas));
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva())
      return;
   if(!arnes.EnVentana())
      return;

   // La barra 1 es la ultima CERRADA: es la que pudo generar la senal.
   // La barra 0 se esta formando y leerla seria usar el futuro.
   datetime senal = iTime(_Symbol, _Period, 1);
   if(senal == 0)
      return;

   bool hay_entrada = Contiene(entradas, senal);
   bool hay_salida   = Contiene(salidas,  senal);

   // Una barra con las DOS senales no hace nada: es la semantica de
   // `from_signals` de vectorbt, que ante el conflicto ignora ambas y mantiene
   // la posicion. Cerrando y reabriendo, el control de calibracion divergia en
   // las 5 barras de toda la serie donde eso pasa, y esa divergencia parecia
   // un fallo del port cuando era del arnes (decisions/0074).
   if(hay_entrada && hay_salida)
      return;

   if(arnes.Abierto() && hay_salida)
      arnes.Cerrar();

   if(!arnes.Abierto() && hay_entrada)
      arnes.AbrirLargo();
  }

//+------------------------------------------------------------------+
//| Busqueda binaria: los arrays vienen ordenados del CSV.           |
//+------------------------------------------------------------------+
bool Contiene(const datetime &marcas[], const datetime buscada)
  {
   int bajo = 0, alto = ArraySize(marcas) - 1;
   while(bajo <= alto)
     {
      int medio = (bajo + alto) / 2;
      if(marcas[medio] == buscada) return(true);
      if(marcas[medio] <  buscada) bajo = medio + 1;
      else                         alto = medio - 1;
     }
   return(false);
  }

//+------------------------------------------------------------------+
//| CSV: barra_senal,tipo   con tipo en {entrada, salida}            |
//+------------------------------------------------------------------+
bool LeerSenales(const string archivo)
  {
   // FILE_COMMON: idem, el agente del tester no ve MQL5/Files.
   int f = FileOpen(archivo, FILE_READ | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
   if(f == INVALID_HANDLE)
     {
      Print("ReplaySenales: no se pudo abrir ", archivo, " error ", GetLastError());
      return(false);
     }

   ArrayResize(entradas, 0);
   ArrayResize(salidas,  0);

   // Cabecera.
   for(int c = 0; c < 2 && !FileIsEnding(f); c++)
      FileReadString(f);

   while(!FileIsEnding(f))
     {
      string marca = FileReadString(f);
      if(StringLen(marca) == 0)
         break;
      string tipo = FileReadString(f);

      datetime t = StringToTime(marca);
      if(tipo == "entrada")
        {
         int n = ArraySize(entradas);
         ArrayResize(entradas, n + 1);
         entradas[n] = t;
        }
      else if(tipo == "salida")
        {
         int n = ArraySize(salidas);
         ArrayResize(salidas, n + 1);
         salidas[n] = t;
        }
     }
   FileClose(f);

   ArraySort(entradas);
   ArraySort(salidas);
   return(ArraySize(entradas) > 0);
  }
//+------------------------------------------------------------------+
