//+------------------------------------------------------------------+
//| TesisArnes.mqh                                                   |
//| Lo que comparten todos los ports: ejecucion, sizing y volcado.   |
//|                                                                  |
//| Fuente: decisions/0059 y decisions/0061.                         |
//|                                                                  |
//| SEMANTICA DE EJECUCION — LA REGLA MAS IMPORTANTE                 |
//|   El motor del repo decide con el CIERRE de la barra i y ejecuta |
//|   en la APERTURA de la barra i+1. En el tester, con el modelo    |
//|   "solo aperturas", OnTick dispara justo en la apertura de cada  |
//|   barra: ahi la barra 0 es la que se esta formando y la barra 1  |
//|   es la ultima cerrada.                                          |
//|                                                                  |
//|   Por eso TODO port lee indicadores desde el indice 1 y opera a  |
//|   mercado en el acto. Leer el indice 0 seria usar informacion    |
//|   que en ese instante no existe.                                 |
//|                                                                  |
//| SOLO LARGOS — NO ES UN OLVIDO                                    |
//|   run_backtest llama a from_signals sin short_entries, asi que   |
//|   VectorBT abre LARGO en cada senal, sin importar lo que el      |
//|   codigo Python creyera estar haciendo. Medido en decisions/0061:|
//|   la estrategia Donchian aprobada lleva position=-1 en su        |
//|   contabilidad interna y sus rupturas bajistas se ejecutaron     |
//|   como compras.                                                  |
//|                                                                  |
//|   Un port que abra cortos donde el Python escribe position=-1    |
//|   divergiria en cerca de la mitad de las operaciones, y el port  |
//|   estaria bien y el emparejamiento mal. NO "ARREGLAR" ESTO.      |
//|                                                                  |
//| SIZING AL 100% DE LA EQUITY                                      |
//|   Replica la composicion del motor propio: sin esto una curva    |
//|   compone y la otra es lineal, y no se pueden superponer.        |
//|   Cuando el lote choca con el minimo, el maximo o el margen, se  |
//|   REGISTRA en la operacion en vez de recortarse en silencio.     |
//+------------------------------------------------------------------+
#property strict

#include <Trade/Trade.mqh>

#define TESIS_SIN_AVISO   ""
#define TESIS_LOTE_MIN    "lote por debajo del minimo del simbolo"
#define TESIS_LOTE_MAX    "lote por encima del maximo del simbolo"
#define TESIS_SIN_MARGEN  "margen insuficiente para el lote al 100% de equity"
#define TESIS_CIERRE_DIFERIDO "el cierre fue rechazado y se reintento en barras posteriores"

//+------------------------------------------------------------------+
struct TesisOperacion
  {
   int      n;
   datetime barra_ejecucion_entrada;
   double   precio_entrada;
   datetime barra_ejecucion_salida;
   double   precio_salida;
   double   tamano;          // en unidades del instrumento, no en lotes
   double   lotes;
   double   beneficio;       // P&L del precio, en DIVISA DE CUENTA
   double   swap;            // financiacion acumulada
   double   comision;
   string   aviso;           // vacio = el tamano pedido se pudo ejecutar
  };

//+------------------------------------------------------------------+
class CTesisArnes
  {
private:
   CTrade            m_trade;
   string            m_simbolo;
   datetime          m_desde;
   datetime          m_hasta;
   string            m_csv;

   datetime          m_ultima_barra;
   //--- Un cierre rechazado NO se da por bueno: ver Cerrar().
   bool              m_cierre_pendiente;
   int               m_barras_diferido;
   TesisOperacion    m_ops[];
   int               m_n_ops;
   bool              m_abierto;
   TesisOperacion    m_actual;

public:
                     CTesisArnes(void): m_ultima_barra(0), m_n_ops(0), m_abierto(false),
                                        m_cierre_pendiente(false), m_barras_diferido(0) {}

   //--- Configuracion. Las fechas de corte llegan como parametros de
   //--- entrada del EA y NO se recalculan aca: si se recalcularan, un
   //--- redondeo distinto moveria el corte y las dos mitades dejarian de
   //--- ser comparables con las de Python.
   void Inicio(const string simbolo, const datetime desde,
               const datetime hasta, const string csv)
     {
      m_simbolo = simbolo;
      m_desde   = desde;
      m_hasta   = hasta;
      m_csv     = csv;
      m_trade.SetExpertMagicNumber(MagicoDelNombre());
      m_trade.SetTypeFillingBySymbol(simbolo);
     }

   //--- El numero magico sale del PROPIO identificador de la estrategia.
   //---
   //--- Antes era 590061 fijo para todas: en el tester da igual, porque cada
   //--- corrida lleva un solo experto, pero operando en la misma cuenta las
   //--- operaciones de las 31 quedarian indistinguibles en el historial.
   //---
   //--- Cada identificador termina en ocho digitos hexadecimales unicos
   //--- (INTR_usdchf_1h_032efbf9), asi que ese valor ES el identificador: el
   //--- magico 53476281 se lee de vuelta como 0x032efbf9 y lleva directo a la
   //--- estrategia, sin tabla de equivalencias que mantener.
   //---
   //--- Si el nombre no termina en ocho hexadecimales se cae al valor viejo,
   //--- para que un experto de prueba siga funcionando.
   ulong MagicoDelNombre(void)
     {
      string nombre = MQLInfoString(MQL_PROGRAM_NAME);
      int largo = StringLen(nombre);
      if(largo < 8)
         return(590061);
      string cola = StringSubstr(nombre, largo - 8, 8);
      ulong valor = 0;
      for(int i = 0; i < 8; i++)
        {
         ushort c = StringGetCharacter(cola, i);
         int d;
         if(c >= '0' && c <= '9')      d = c - '0';
         else if(c >= 'a' && c <= 'f') d = 10 + c - 'a';
         else if(c >= 'A' && c <= 'F') d = 10 + c - 'A';
         else return(590061);          // no es hexadecimal: valor de respaldo
         valor = valor * 16 + d;
        }
      return(valor == 0 ? 590061 : valor);
     }


   //--- Beneficio, swap y comision de un deal, POR SEPARADO.
   //---
   //--- Sumarlos en una cifra impide responder la pregunta que importa:
   //--- cuanto del resultado es la señal y cuanto es la financiacion. En los
   //--- cruces de yen el carry puede aportar mas que el precio (decisions/0113),
   //--- y esa separacion es un resultado de la tesis, no un detalle contable.
   void SumarDeal(const ulong ticket, double &beneficio, double &swap,
                  double &comision)
     {
      if(ticket == 0)
         return;
      //--- HistorySelect ANTES. Sin cargar la historia, HistoryDealSelect
      //--- devuelve falso o selecciona otro deal: medido sobre 332 filas, el
      //--- 83% salian con el beneficio a cero o con el signo cambiado, y solo
      //--- 2018 —cuando la historia aun era corta— cuadraba.
      if(!HistoryDealSelect(ticket))
        {
         HistorySelect(0, TimeCurrent());
         if(!HistoryDealSelect(ticket))
            return;
        }
      beneficio += HistoryDealGetDouble(ticket, DEAL_PROFIT);
      swap      += HistoryDealGetDouble(ticket, DEAL_SWAP);
      comision  += HistoryDealGetDouble(ticket, DEAL_COMMISSION);
     }

   //--- Verdadero una sola vez por barra, en su apertura.
   bool BarraNueva(void)
     {
      datetime actual = (datetime)SeriesInfoInteger(m_simbolo, _Period, SERIES_LASTBAR_DATE);
      if(actual == m_ultima_barra)
         return(false);
      m_ultima_barra = actual;
      //--- El reintento vive aqui porque es lo unico que todo port llama en
      //--- cada barra: la maquina de estados del EA ya se dio por plana y no
      //--- volveria a pedir el cierre nunca.
      if(m_cierre_pendiente)
         ReintentarCierre();
      return(true);
     }

   bool EnVentana(void)
     {
      datetime t = m_ultima_barra;
      return(t >= m_desde && t < m_hasta);
     }

   bool Abierto(void) const { return(m_abierto); }

   datetime BarraActual(void) const { return(m_ultima_barra); }

   //--- Abre largo al 100% de la equity. Ver la cabecera: solo largos.
   bool AbrirLargo(void)
     {
      if(m_abierto)
         return(false);

      string aviso = TESIS_SIN_AVISO;
      double precio = SymbolInfoDouble(m_simbolo, SYMBOL_ASK);
      double lotes  = LotesAl100(precio, aviso);
      if(lotes <= 0.0)
         return(false);

      if(!m_trade.Buy(lotes, m_simbolo))
         return(false);

      double contrato = SymbolInfoDouble(m_simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
      m_actual.n                       = m_n_ops;
      m_actual.barra_ejecucion_entrada = m_ultima_barra;
      m_actual.precio_entrada          = m_trade.ResultPrice();
      m_actual.lotes                   = lotes;
      m_actual.tamano                  = lotes * contrato;
      m_actual.aviso                   = aviso;
      m_actual.beneficio = 0.0; m_actual.swap = 0.0; m_actual.comision = 0.0;
      //--- La comision de apertura ya esta en su deal.
      SumarDeal(m_trade.ResultDeal(), m_actual.beneficio, m_actual.swap,
                m_actual.comision);
      m_abierto                        = true;
      return(true);
     }

   //--- UN CIERRE RECHAZADO NO SE DA POR CERRADO
   //---
   //--- Antes se archivaba la operacion y se ponia m_abierto = false pasara lo
   //--- que pasase. MT5 seguia con la posicion abierta, la apertura siguiente
   //--- añadia otra encima, y desde ahi cada cierre liquidaba un AGREGADO que
   //--- no correspondia a ninguna fila del CSV: un solo rechazo en la apertura
   //--- 18 estropeaba la contabilidad de las 148 siguientes (decisions/0114).
   //---
   //--- Ahora la operacion queda pendiente y se reintenta en cada barra nueva.
   //--- No recupera lo que el broker no ejecuta —a las 00:00 no ejecuta nada—,
   //--- pero deja medible todo lo demas.
   bool Cerrar(void)
     {
      if(!m_abierto)
         return(false);
      if(!m_trade.PositionClose(m_simbolo))
        {
         m_cierre_pendiente = true;
         m_barras_diferido  = 0;
         m_actual.aviso     = TESIS_CIERRE_DIFERIDO;
         return(false);
        }
      Archivar();
      return(true);
     }

   //--- Vuelca el CSV. Llamar desde OnDeinit.
   //--- Una operacion que quedo pendiente se escribe igual, con su aviso: una
   //--- apertura que desaparece del archivo es indistinguible de una que nunca
   //--- se intento (decisions/0104).
   void Fin(void)
     {
      // FILE_ANSI es obligatorio: sin el, FileWrite escribe UTF-16 y el
      // lector de Python trae basura sin dar ningun error.
      // FILE_COMMON: el agente del tester corre en su propio sandbox y no ve
      // MQL5/Files del terminal. La carpeta comun la ven los dos
      // (decisions/0074).
      if(m_abierto)
        {
         m_actual.aviso = TESIS_CIERRE_DIFERIDO;
         Archivar();
        }
      int f = FileOpen(m_csv, FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
      if(f == INVALID_HANDLE)
        {
         Print("TesisArnes: no se pudo abrir ", m_csv, " error ", GetLastError());
         return;
        }

      FileWrite(f, "n", "direccion",
                "barra_ejecucion_entrada", "precio_entrada",
                "barra_ejecucion_salida", "precio_salida",
                "tamano", "lotes", "beneficio", "swap", "comision", "aviso");

      int digitos = (int)SymbolInfoInteger(m_simbolo, SYMBOL_DIGITS);
      for(int i = 0; i < m_n_ops; i++)
        {
         FileWrite(f,
                   IntegerToString(m_ops[i].n),
                   "largo",
                   TimeToString(m_ops[i].barra_ejecucion_entrada, TIME_DATE | TIME_MINUTES),
                   DoubleToString(m_ops[i].precio_entrada, digitos),
                   TimeToString(m_ops[i].barra_ejecucion_salida, TIME_DATE | TIME_MINUTES),
                   DoubleToString(m_ops[i].precio_salida, digitos),
                   DoubleToString(m_ops[i].tamano, 8),
                   DoubleToString(m_ops[i].lotes, 4),
                   DoubleToString(m_ops[i].beneficio, 2),
                   DoubleToString(m_ops[i].swap, 2),
                   DoubleToString(m_ops[i].comision, 2),
                   m_ops[i].aviso);
        }
      FileClose(f);
      Print("TesisArnes: ", m_n_ops, " operaciones escritas en ", m_csv);
     }

private:
   //--- Archiva la operacion en curso y deja el arnes plano.
   void Archivar(void)
     {
      m_actual.barra_ejecucion_salida = m_ultima_barra;
      if(m_trade.ResultPrice() > 0.0)
         m_actual.precio_salida = m_trade.ResultPrice();
      SumarDeal(m_trade.ResultDeal(), m_actual.beneficio, m_actual.swap,
                m_actual.comision);
      ArrayResize(m_ops, m_n_ops + 1);
      m_ops[m_n_ops] = m_actual;
      m_n_ops++;
      m_abierto          = false;
      m_cierre_pendiente = false;
     }

   //--- Reintenta el cierre que el broker rechazo. Mientras no se cierre, el
   //--- arnes NO esta plano y ninguna apertura nueva puede ejecutarse.
   void ReintentarCierre(void)
     {
      m_barras_diferido++;
      if(!m_trade.PositionClose(m_simbolo))
         return;
      Archivar();
     }

   //--- Lote cuyo nocional equivale al 100% de la equity actual.
   double LotesAl100(const double precio, string &aviso)
     {
      double equity   = AccountInfoDouble(ACCOUNT_EQUITY);
      double contrato = SymbolInfoDouble(m_simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
      if(precio <= 0.0 || contrato <= 0.0)
         return(0.0);

   //--- VALOR DE UN LOTE EN LA DIVISA DE LA CUENTA
   //---
   //--- `precio * contrato` esta en la divisa de COTIZACION, no en la de la
   //--- cuenta. En AUDJPY eso son yenes: dividir un importe en dolares por una
   //--- cifra en yenes no significa nada, y el nocional sale unas cien veces
   //--- mas chico de lo pedido.
   //---
   //--- `tick_value / tick_size` es el valor EN DIVISA DE CUENTA de una unidad
   //--- de precio, por lote, y ya lleva la conversion dentro. Medido en el
   //--- terminal: AUDJPY 1 lote = 72.134 USD, USDJPY = 99.960, USDCHF = 99.881,
   //--- EURUSD = 116.221, XAUUSD = 440.628.
   //---
   //--- Cuando la cotizacion YA es la divisa de la cuenta, `tick_value/tick_size`
   //--- es exactamente el tamano de contrato —comprobado: 100.000 en EURUSD,
   //--- 100 en XAUUSD, 1 en US500—, asi que esta formula GENERALIZA la anterior
   //--- y no mueve nada en los simbolos sembrados, que se crean con
   //--- tick_value = punto * contrato (decisions/0112).
   double unidad = contrato;
   double ts = SymbolInfoDouble(m_simbolo, SYMBOL_TRADE_TICK_SIZE);
   double tv = SymbolInfoDouble(m_simbolo, SYMBOL_TRADE_TICK_VALUE);
   if(ts > 0.0 && tv > 0.0)
      unidad = tv / ts;

      double crudo = equity / (precio * unidad);

      double paso = SymbolInfoDouble(m_simbolo, SYMBOL_VOLUME_STEP);
      double min  = SymbolInfoDouble(m_simbolo, SYMBOL_VOLUME_MIN);
      double max  = SymbolInfoDouble(m_simbolo, SYMBOL_VOLUME_MAX);

      double lotes = (paso > 0.0) ? MathFloor(crudo / paso) * paso : crudo;

      // Los topes se registran, no se silencian: una corrida entera al lote
      // minimo dejaria de medir la estrategia y nada lo delataria.
      if(lotes < min) { lotes = min; aviso = TESIS_LOTE_MIN; }
      if(lotes > max) { lotes = max; aviso = TESIS_LOTE_MAX; }

      double margen = 0.0;
      if(OrderCalcMargin(ORDER_TYPE_BUY, m_simbolo, lotes, precio, margen)
         && margen > AccountInfoDouble(ACCOUNT_MARGIN_FREE))
         aviso = TESIS_SIN_MARGEN;

      return(NormalizeDouble(lotes, 2));
     }
  };
//+------------------------------------------------------------------+
