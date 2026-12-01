//+------------------------------------------------------------------+
//| SembrarSimbolo.mq5                                               |
//| Crea el simbolo personalizado con las barras del repo.           |
//|                                                                  |
//| Fuente: decisions/0059.                                          |
//|                                                                  |
//| POR QUE ESTO ES UN SCRIPT Y NO PYTHON                            |
//|   La libreria MetaTrader5 de Python NO puede crear simbolos      |
//|   personalizados ni correr el Strategy Tester. Solo expone datos |
//|   y trading en vivo. La siembra tiene que ocurrir dentro del     |
//|   terminal.                                                      |
//|                                                                  |
//| POR QUE LAS BARRAS SON M1                                        |
//|   Un simbolo personalizado guarda su historia en minutos y MT5   |
//|   construye los timeframes altos agregando. team_agent/mt5/      |
//|   siembra.py emite cuatro M1 por cada barra del repo, dispuestas |
//|   para que esa agregacion devuelva exactamente la barra original.|
//|                                                                  |
//| SPREAD Y COMISION EN CERO                                        |
//|   El coste en bps se aplica despues, en Python. El del repo es   |
//|   proporcional y el spread de MT5 es absoluto: sobre oro de 1300 |
//|   a 3000 los dos modelos divergen solos, y esa divergencia se    |
//|   leeria como un fallo del port.                                 |
//+------------------------------------------------------------------+
#property strict
#property script_show_inputs

input string InpArchivo   = "xauusd_4h_m1.csv";  // CSV en MQL5/Files
input string InpSimbolo   = "XAUUSD_TESIS";      // nombre del simbolo a crear
input int    InpDigitos   = 2;                   // decimales del precio
input double InpContrato  = 100.0;               // tamano del contrato
input bool   InpRehacer   = true;                // borrar y recrear si ya existe

//+------------------------------------------------------------------+
void OnStart()
  {
   if(!PrepararSimbolo())
      return;

   MqlRates barras[];
   int n = LeerCsv(InpArchivo, barras);
   if(n <= 0)
     {
      Print("SembrarSimbolo: no se leyo ninguna barra de ", InpArchivo);
      return;
     }

   int escritas = CustomRatesUpdate(InpSimbolo, barras);
   if(escritas < 0)
     {
      Print("SembrarSimbolo: CustomRatesUpdate fallo, error ", GetLastError());
      return;
     }

   SymbolSelect(InpSimbolo, true);
   PrintFormat("SembrarSimbolo: %d barras M1 leidas, %d escritas en %s",
               n, escritas, InpSimbolo);
   PrintFormat("Primera: %s   Ultima: %s",
               TimeToString(barras[0].time, TIME_DATE | TIME_MINUTES),
               TimeToString(barras[n - 1].time, TIME_DATE | TIME_MINUTES));
  }

//+------------------------------------------------------------------+
bool PrepararSimbolo()
  {
   if(CustomSymbolCreate(InpSimbolo, "Tesis"))
     {
      // Recien creado: nada que limpiar.
     }
   else if(InpRehacer)
     {
      // Ya existia. Se vacia en vez de reutilizarse: dejar barras viejas
      // mezcladas con las nuevas es corrupcion silenciosa.
      SymbolSelect(InpSimbolo, false);
      if(!CustomRatesDelete(InpSimbolo, 0, D'2100.01.01'))
         Print("SembrarSimbolo: aviso, no se pudo vaciar la historia previa");
     }
   else
     {
      Print("SembrarSimbolo: ", InpSimbolo, " ya existe y InpRehacer es false");
      return(false);
     }

   double punto = MathPow(10.0, -InpDigitos);

   CustomSymbolSetInteger(InpSimbolo, SYMBOL_DIGITS, InpDigitos);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_POINT, punto);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_TRADE_TICK_SIZE, punto);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_TRADE_TICK_VALUE, punto * InpContrato);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_TRADE_CONTRACT_SIZE, InpContrato);

   // Coste cero: lo aplica Python (decisions/0059).
   CustomSymbolSetInteger(InpSimbolo, SYMBOL_SPREAD_FLOAT, false);
   CustomSymbolSetInteger(InpSimbolo, SYMBOL_SPREAD, 0);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_SWAP_LONG, 0.0);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_SWAP_SHORT, 0.0);

   CustomSymbolSetInteger(InpSimbolo, SYMBOL_TRADE_MODE, SYMBOL_TRADE_MODE_FULL);
   CustomSymbolSetInteger(InpSimbolo, SYMBOL_TRADE_CALC_MODE, SYMBOL_CALC_MODE_CFD);
   CustomSymbolSetInteger(InpSimbolo, SYMBOL_TRADE_EXEMODE, SYMBOL_TRADE_EXECUTION_INSTANT);

   // Lote minimo fino: el sizing al 100% de equity produce fracciones.
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_VOLUME_MIN, 0.01);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_VOLUME_STEP, 0.01);
   CustomSymbolSetDouble(InpSimbolo, SYMBOL_VOLUME_MAX, 10000.0);

   // TASA DE MARGEN: sin esto el simbolo pide el NOCIONAL COMPLETO.
   //
   // SYMBOL_CALC_MODE_CFD calcula el margen como lotes x contrato x precio x
   // tasa, y NO aplica el Leverage del .ini. Con la tasa por defecto de 1.0 el
   // margen es el 100% del nocional.
   //
   // A las estrategias de un instrumento no les estorbo nunca porque abren
   // justo al 100% de la equity y cabia raspando. A las de par si: abren el
   // 50% en la pata corta y el 75% en la larga (decisions/0105), y el tester
   // rechazo LAS 174 aperturas con
   //
   //     Equity 99848.41, Margin: 124681.33, FreeMargin: -24832.92
   //     not enough money [instant buy 3.47 GBPJPY_TESIS_4H at 215.551]
   //
   // Es la diferencia fisica entre los dos motores: en VectorBT vender AÑADE
   // efectivo —de ahi que la larga llegue al 75%—, y en MT5 vender CONSUME
   // margen. Subir el deposito no ayuda: el 125% es una razon, no una cifra.
   //
   // La tasa NO cambia ningun tamaño ni ningun precio: solo decide si la orden
   // es costeable. Por eso re-sembrar con esto deja las 61 verificadas igual.
   for(int tipo = ORDER_TYPE_BUY; tipo <= ORDER_TYPE_SELL_STOP_LIMIT; tipo++)
      CustomSymbolSetMarginRate(InpSimbolo, (ENUM_ORDER_TYPE)tipo, 0.01, 0.01);

   CustomSymbolSetString(InpSimbolo, SYMBOL_CURRENCY_BASE, "USD");
   CustomSymbolSetString(InpSimbolo, SYMBOL_CURRENCY_PROFIT, "USD");
   CustomSymbolSetString(InpSimbolo, SYMBOL_CURRENCY_MARGIN, "USD");

   // SESION ABIERTA LAS 24H LOS 7 DIAS — SIN ESTO CustomRatesUpdate DESCARTA
   // BARRAS EN SILENCIO.
   //
   // Un simbolo personalizado recien creado no tiene ninguna sesion de
   // cotizacion/trading definida (todos los dias quedan sin sesion = "cerrado").
   // Nunca estorbo con los instrumentos sembrados antes: un par de FX no tiene
   // barras el fin de semana y una accion no las tiene fuera de su horario de
   // bolsa, asi que coincidia por casualidad con "cerrado" los momentos donde
   // tampoco habia datos que insertar. BTCUSD y ETHUSD cotizan con huecos
   // irregulares entre semana y fines de semana cortos, y esas barras SI
   // existen en los datos del repo: CustomRatesUpdate las descarta sin avisar,
   // devuelve el mismo numero de "escritas" que de "leidas", y el hueco solo
   // aparece al conciliar contra Python (20 operaciones aisladas en 67.865
   // barras de BREA_btcusd_1h_93c1a132, 89,74% en vez de 100%).
   for(int dia = 0; dia <= 6; dia++)
     {
      CustomSymbolSetSessionQuote(InpSimbolo, (ENUM_DAY_OF_WEEK)dia, 0, 0, 24 * 3600);
      CustomSymbolSetSessionTrade(InpSimbolo, (ENUM_DAY_OF_WEEK)dia, 0, 0, 24 * 3600);
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Lee el CSV que escribe team_agent/mt5/siembra.py                 |
//| Cabecera: timestamp,open,high,low,close,volume                   |
//| Fecha:    YYYY.MM.DD HH:MM                                       |
//+------------------------------------------------------------------+
int LeerCsv(const string archivo, MqlRates &barras[])
  {
   int f = FileOpen(archivo, FILE_READ | FILE_CSV | FILE_ANSI, ',');
   if(f == INVALID_HANDLE)
     {
      Print("SembrarSimbolo: no se pudo abrir ", archivo, " error ", GetLastError());
      return(-1);
     }

   int n = 0;
   int capacidad = 4096;
   ArrayResize(barras, capacidad);

   // La primera linea es la cabecera.
   for(int c = 0; c < 6 && !FileIsEnding(f); c++)
      FileReadString(f);

   while(!FileIsEnding(f))
     {
      string marca = FileReadString(f);
      if(StringLen(marca) == 0)
         break;

      if(n >= capacidad)
        {
         capacidad *= 2;
         ArrayResize(barras, capacidad);
        }

      barras[n].time        = StringToTime(marca);
      barras[n].open        = StringToDouble(FileReadString(f));
      barras[n].high        = StringToDouble(FileReadString(f));
      barras[n].low         = StringToDouble(FileReadString(f));
      barras[n].close       = StringToDouble(FileReadString(f));
      barras[n].tick_volume = (long)StringToDouble(FileReadString(f));
      barras[n].real_volume = 0;
      barras[n].spread      = 0;
      n++;
     }
   FileClose(f);

   ArrayResize(barras, n);
   return(n);
  }
//+------------------------------------------------------------------+
