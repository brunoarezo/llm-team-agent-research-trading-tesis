//+------------------------------------------------------------------+
//| TesisArnesPar.mqh                                                |
//| Lo que comparten los ports de PAR: dos patas opuestas, sizing    |
//| asimetrico, lectura del segundo simbolo y volcado.               |
//|                                                                  |
//| Fuente: decisions/0059, 0098, 0105 y el diseno                   |
//| docs/superpowers/specs/2026-09-07-pares-en-mt5-design.md         |
//|                                                                  |
//| POR QUE UN ARNES APARTE                                          |
//|   TesisArnes.mqh lo incluyen los 35 ports ya verificados al      |
//|   100%. Anadirle cortos y una segunda pata obligaria a           |
//|   re-verificarlos todos para no ganar nada.                      |
//|                                                                  |
//| LA PATA B SE LEE POR MARCA DE TIEMPO, NUNCA POR DESPLAZAMIENTO   |
//|   El tester corre UN simbolo por pasada y avanza sus barras; la  |
//|   serie del segundo se actualiza cuando cierra SU barra, que     |
//|   llega despues.                                                 |
//|                                                                  |
//|   Medido sobre AUDJPY_TESIS_4H con GBPJPY_TESIS_4H, 12.710       |
//|   barras: leer B en el mismo desplazamiento alinea 0 barras. El  |
//|   96,6% va una barra atras y el 3,4% no —los saltos de fin de    |
//|   semana, donde "una barra atras" son sesenta horas de reloj—,   |
//|   asi que compensar con un desplazamiento fijo funcionaria casi  |
//|   siempre y fallaria EN SILENCIO justo en los huecos.            |
//|                                                                  |
//|   iBarShift(B, periodo, hora_de_A, exact=true) encuentra la      |
//|   barra en el 100% de las 12.710. Es lo que usa CierreDeB.       |
//|                                                                  |
//| EL REPARTO NO ES 50/50                                           |
//|   El motor usa size_type="percent" con call_seq="auto", que      |
//|   VENDE PRIMERO: el efectivo de la venta entra en la base del    |
//|   porcentaje siguiente. Medido sobre 176 aperturas, la pata      |
//|   corta se lleva el 50% de la equity y la larga el 75%           |
//|   (decisions/0105).                                              |
//|                                                                  |
//|   Replicarlo al 50/50 moveria todas las metricas. Por eso este   |
//|   arnes abre SIEMPRE la corta primero y la larga despues, con    |
//|   sus dos fracciones distintas. NO "ARREGLAR" ESTO.              |
//|                                                                  |
//| LAS DOS PATAS O NINGUNA                                          |
//|   El motor exige precio en las dos (`precio.notna().all`). Si la |
//|   segunda no abre —market closed en un borde de sesion, margen—  |
//|   este arnes CIERRA la primera en el acto y marca la operacion.  |
//|   Una pata desnuda no es la estrategia.                          |
//|                                                                  |
//|   Las dos filas se escriben igual, con precios a cero en la que  |
//|   no llego a abrir: una apertura omitida seria indistinguible de |
//|   una que nunca se intento, que es el error de decisions/0104.   |
//+------------------------------------------------------------------+
#property strict

#include <Trade/Trade.mqh>

#define TESIS_SIN_AVISO      ""
#define TESIS_LOTE_MIN       "lote por debajo del minimo del simbolo"
#define TESIS_LOTE_MAX       "lote por encima del maximo del simbolo"
#define TESIS_SIN_MARGEN     "margen insuficiente para el lote pedido"
#define TESIS_PATA_HUERFANA  "la segunda pata no abrio: apertura abortada"
#define TESIS_SALIDA_PARCIAL "una pata no se pudo cerrar"
#define TESIS_CIERRE_DIFERIDO "el cierre fue rechazado y se reintento en barras posteriores"

//--- Fracciones de la equity. Ver la cabecera: NO son iguales.
#define TESIS_FRACCION_CORTA 0.50
#define TESIS_FRACCION_LARGA 0.75

//+------------------------------------------------------------------+
struct TesisPata
  {
   string   simbolo;
   string   direccion;       // "largo" | "corto"
   double   precio_entrada;
   double   precio_salida;
   double   tamano;          // unidades del instrumento, no lotes
   double   lotes;
   double   beneficio;       // P&L del precio, en DIVISA DE CUENTA
   double   swap;            // financiacion acumulada
   double   comision;
   string   aviso;
  };

//+------------------------------------------------------------------+
struct TesisAperturaPar
  {
   int      n;
   datetime barra_ejecucion_entrada;
   datetime barra_ejecucion_salida;
   TesisPata pata_a;
   TesisPata pata_b;
   string   aviso;           // vacio = las dos patas se ejecutaron
  };

//+------------------------------------------------------------------+
class CTesisArnesPar
  {
private:
   CTrade            m_trade;
   string            m_simbolo_a;
   string            m_simbolo_b;
   datetime          m_desde;
   datetime          m_hasta;
   string            m_csv;

   datetime          m_ultima_barra;
   //--- Un cierre rechazado NO se da por bueno: ver Cerrar().
   bool              m_cierre_pendiente;
   int               m_barras_diferido;
   TesisAperturaPar  m_ops[];
   int               m_n_ops;
   bool              m_abierto;
   bool              m_largo;      // direccion del SPREAD, no de una pata
   TesisAperturaPar  m_actual;

public:
                     CTesisArnesPar(void): m_ultima_barra(0), m_n_ops(0),
                                           m_abierto(false), m_largo(false),
                                           m_cierre_pendiente(false),
                                           m_barras_diferido(0) {}

   //--- El simbolo A es el del grafico; B se lee por marca de tiempo.
   //--- Cual es cual lo fija el identificador de la estrategia, no una
   //--- convencion: en PAIR_audjpy-gbpjpy_4h_eb7f136f, A es audjpy.
   //--- Invertirlos invertiria la estrategia entera.
   void Inicio(const string simbolo_a, const string simbolo_b,
               const datetime desde, const datetime hasta, const string csv)
     {
      m_simbolo_a = simbolo_a;
      m_simbolo_b = simbolo_b;
      m_desde     = desde;
      m_hasta     = hasta;
      m_csv       = csv;
      m_trade.SetExpertMagicNumber(MagicoDelNombre());
      m_trade.SetTypeFillingBySymbol(simbolo_a);
     }

   //--- Identico a TesisArnes: el magico ES el identificador. Los ocho
   //--- hexadecimales finales del nombre llevan de vuelta a la estrategia
   //--- sin tabla de equivalencias que mantener.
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
         else return(590061);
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

   //--- Verdadero una sola vez por barra de A, en su apertura.
   bool BarraNueva(void)
     {
      datetime actual = (datetime)SeriesInfoInteger(m_simbolo_a, _Period, SERIES_LASTBAR_DATE);
      if(actual == m_ultima_barra)
         return(false);
      m_ultima_barra = actual;
      //--- El reintento vive aqui porque es lo unico que todo port llama en
      //--- cada barra: la maquina de estados del EA ya se dio por plana.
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

   bool SpreadLargo(void) const { return(m_largo); }

   datetime HoraDeLaBarra(void) const { return(m_ultima_barra); }

   //--- La barra de B se busca por marca de tiempo EXACTA. Ver la cabecera:
   //--- por desplazamiento no alinea ni una de 12.710.
   bool CierreDeB(const datetime hora, double &salida)
     {
      int s = iBarShift(m_simbolo_b, _Period, hora, true);
      if(s < 0)                          // no existe esa barra: no se opera
         return(false);
      salida = iClose(m_simbolo_b, _Period, s);
      return(salida > 0.0);
     }

   //--- Cierre de A en la barra de indice `desplazamiento` (1 = ultima cerrada).
   double CierreDeA(const int desplazamiento)
     {
      return(iClose(m_simbolo_a, _Period, desplazamiento));
     }

   //--- Largo el spread = comprar A y vender B. Corto, al reves.
   //---
   //--- La CORTA se abre primero: es el orden del motor y el que produce el
   //--- reparto 50/75 (decisions/0105).
   bool AbrirSpread(const bool largo)
     {
      //--- Replica OppositeEntryMode.Close del motor. El tamano porcentual no
      //--- admite invertir posicion, y cerrar sin abrir PIERDE la operacion del
      //--- giro (decisions/0048). El contrato exige salir antes de girar y
      //--- smoke_test_par lo comprueba, asi que esto es la red de seguridad.
      //--- NO "mejorarlo" abriendo: el trabajo del arnes es emparejar.
      if(m_abierto && largo != m_largo)
        {
         Cerrar();
         return(false);
        }
      if(m_abierto)
         return(false);

      //--- Una sola lectura de equity para las dos patas: la equity no cambia
      //--- al abrir una posicion, y leerla dos veces solo introduciria ruido.
      double equity = AccountInfoDouble(ACCOUNT_EQUITY);
      if(equity <= 0.0)
         return(false);

      string sim_corto = largo ? m_simbolo_b : m_simbolo_a;
      string sim_largo = largo ? m_simbolo_a : m_simbolo_b;

      TesisPata corta, larga;
      ArmarPata(corta, sim_corto, "corto");
      ArmarPata(larga, sim_largo, "largo");

      //--- Primero la corta. Si no abre, no se ha tocado nada.
      if(!AbrirPata(corta, equity * TESIS_FRACCION_CORTA))
         return(false);

      //--- Y si la LARGA no abre, la corta queda desnuda: se cierra en el acto
      //--- y la apertura se registra abortada, con sus dos filas.
      if(!AbrirPata(larga, equity * TESIS_FRACCION_LARGA))
        {
         CerrarPata(corta);
         corta.aviso = TESIS_PATA_HUERFANA;
         larga.aviso = TESIS_PATA_HUERFANA;
         Registrar(largo, corta, larga, TESIS_PATA_HUERFANA);
         return(false);
        }

      m_actual.n                       = m_n_ops;
      m_actual.barra_ejecucion_entrada = m_ultima_barra;
      AsignarPatas(m_actual, largo, corta, larga);
      m_actual.aviso                   = TESIS_SIN_AVISO;
      m_abierto                        = true;
      m_largo                          = largo;
      return(true);
     }

   //--- Cierra las dos patas y archiva la apertura.
   //--- UN CIERRE RECHAZADO NO SE DA POR CERRADO
   //---
   //--- Antes se archivaba la apertura y se ponia m_abierto = false pasara lo
   //--- que pasase. MT5 seguia con la pata abierta, la apertura siguiente
   //--- añadia otra encima, y desde ahi cada cierre liquidaba un AGREGADO que
   //--- no correspondia a ninguna fila del CSV. Medido: un rechazo en la
   //--- apertura 18 dejaba el 92% de las filas posteriores con el beneficio
   //--- descuadrado, contra el 0% de las anteriores (decisions/0114).
   //---
   //--- Ahora la apertura queda pendiente y se reintenta en cada barra nueva.
   //--- No recupera lo que el broker no ejecuta —a las 00:00 no ejecuta nada—,
   //--- pero deja medible todo lo demas.
   bool Cerrar(void)
     {
      if(!m_abierto)
         return(false);

      bool ok_a = CerrarPata(m_actual.pata_a);
      bool ok_b = CerrarPata(m_actual.pata_b);
      if(!ok_a || !ok_b)
        {
         m_cierre_pendiente = true;
         m_barras_diferido  = 0;
         m_actual.aviso     = TESIS_CIERRE_DIFERIDO;
         return(false);
        }
      ArchivarPar();
      return(true);
     }

   //--- Vuelca el CSV. Llamar desde OnDeinit.
   //---
   //--- UNA FILA POR PATA, unidas por la columna `apertura`. Es la forma de
   //--- records_readable de VectorBT, donde las dos patas comparten
   //--- Entry Timestamp: los dos lados agrupan igual y la comparacion sale
   //--- simetrica por construccion (decisions/0098).
   void Fin(void)
     {
      // FILE_ANSI: sin el, FileWrite escribe UTF-16 y el lector de Python trae
      // basura sin dar ningun error. FILE_COMMON: el agente del tester corre
      // en su propio sandbox y no ve MQL5/Files del terminal (decisions/0074).
      //--- Una apertura pendiente se escribe igual, con su aviso: la que
      //--- desaparece del archivo es indistinguible de la que nunca se
      //--- intento (decisions/0104).
      if(m_abierto)
        {
         m_actual.aviso = TESIS_CIERRE_DIFERIDO;
         ArchivarPar();
        }
      int f = FileOpen(m_csv, FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
      if(f == INVALID_HANDLE)
        {
         Print("TesisArnesPar: no se pudo abrir ", m_csv, " error ", GetLastError());
         return;
        }

      FileWrite(f, "apertura", "simbolo", "direccion",
                "barra_ejecucion_entrada", "precio_entrada",
                "barra_ejecucion_salida", "precio_salida",
                "tamano", "lotes", "beneficio", "swap", "comision", "aviso");

      for(int i = 0; i < m_n_ops; i++)
        {
         EscribirPata(f, m_ops[i], m_ops[i].pata_a);
         EscribirPata(f, m_ops[i], m_ops[i].pata_b);
        }
      FileClose(f);
      Print("TesisArnesPar: ", m_n_ops, " aperturas (", m_n_ops * 2,
            " filas) escritas en ", m_csv);
     }

private:
   //--- Archiva la apertura en curso y deja el arnes plano.
   void ArchivarPar(void)
     {
      m_actual.barra_ejecucion_salida = m_ultima_barra;
      ArrayResize(m_ops, m_n_ops + 1);
      m_ops[m_n_ops] = m_actual;
      m_n_ops++;
      m_abierto          = false;
      m_cierre_pendiente = false;
     }

   //--- Reintenta las patas que el broker rechazo. Mientras quede una viva, el
   //--- arnes NO esta plano y ninguna apertura nueva puede ejecutarse.
   void ReintentarCierre(void)
     {
      m_barras_diferido++;
      bool ok_a = CerrarPata(m_actual.pata_a);
      bool ok_b = CerrarPata(m_actual.pata_b);
      if(ok_a && ok_b)
         ArchivarPar();
     }

   void ArmarPata(TesisPata &p, const string simbolo, const string direccion)
     {
      p.simbolo        = simbolo;
      p.direccion      = direccion;
      p.precio_entrada = 0.0;
      p.precio_salida  = 0.0;
      p.tamano         = 0.0;
      p.lotes          = 0.0;
      p.beneficio      = 0.0;
      p.swap           = 0.0;
      p.comision       = 0.0;
      p.aviso          = TESIS_SIN_AVISO;
     }

   //--- A y B por SIMBOLO, no por direccion: la direccion del spread se deriva
   //--- luego de la pata A, asi que cruzarlas aqui invertiria la lectura.
   void AsignarPatas(TesisAperturaPar &op, const bool largo,
                     const TesisPata &corta, const TesisPata &larga)
     {
      if(largo) { op.pata_a = larga; op.pata_b = corta; }
      else      { op.pata_a = corta; op.pata_b = larga; }
     }

   void Registrar(const bool largo, const TesisPata &corta,
                  const TesisPata &larga, const string aviso)
     {
      TesisAperturaPar op;
      op.n                       = m_n_ops;
      op.barra_ejecucion_entrada = m_ultima_barra;
      op.barra_ejecucion_salida  = m_ultima_barra;
      AsignarPatas(op, largo, corta, larga);
      op.aviso                   = aviso;
      ArrayResize(m_ops, m_n_ops + 1);
      m_ops[m_n_ops] = op;
      m_n_ops++;
     }

   bool AbrirPata(TesisPata &p, const double nocional)
     {
      bool compra = (p.direccion == "largo");
      double precio = SymbolInfoDouble(p.simbolo,
                                       compra ? SYMBOL_ASK : SYMBOL_BID);
      double lotes = LotesPara(p.simbolo, precio, nocional, compra, p.aviso);
      if(lotes <= 0.0)
         return(false);

      m_trade.SetTypeFillingBySymbol(p.simbolo);
      bool ok = compra ? m_trade.Buy(lotes, p.simbolo)
                       : m_trade.Sell(lotes, p.simbolo);
      if(!ok)
         return(false);

      p.precio_entrada = m_trade.ResultPrice();
      p.lotes          = lotes;
      SumarDeal(m_trade.ResultDeal(), p.beneficio, p.swap, p.comision);
      p.tamano         = lotes * SymbolInfoDouble(p.simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
      return(true);
     }

   bool CerrarPata(TesisPata &p)
     {
      //--- Idempotente: una pata ya cerrada no se reintenta. Sin esto, el
      //--- reintento de la pata viva volveria a mandar la orden de la muerta.
      if(p.lotes <= 0.0 || p.precio_salida > 0.0)
         return(true);
      if(!m_trade.PositionClose(p.simbolo))
         return(false);
      p.precio_salida = m_trade.ResultPrice();
      SumarDeal(m_trade.ResultDeal(), p.beneficio, p.swap, p.comision);
      return(true);
     }

   //--- Lote cuyo nocional se acerca por debajo al pedido. Los topes se
   //--- REGISTRAN en la operacion en vez de recortarse en silencio: una
   //--- corrida entera al lote minimo dejaria de medir la estrategia y nada
   //--- lo delataria.
   double LotesPara(const string simbolo, const double precio,
                    const double nocional, const bool compra, string &aviso)
     {
      double contrato = SymbolInfoDouble(simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
      if(precio <= 0.0 || contrato <= 0.0 || nocional <= 0.0)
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
   double ts = SymbolInfoDouble(simbolo, SYMBOL_TRADE_TICK_SIZE);
   double tv = SymbolInfoDouble(simbolo, SYMBOL_TRADE_TICK_VALUE);
   if(ts > 0.0 && tv > 0.0)
      unidad = tv / ts;

      double crudo = nocional / (precio * unidad);

      double paso = SymbolInfoDouble(simbolo, SYMBOL_VOLUME_STEP);
      double min  = SymbolInfoDouble(simbolo, SYMBOL_VOLUME_MIN);
      double max  = SymbolInfoDouble(simbolo, SYMBOL_VOLUME_MAX);

      double lotes = (paso > 0.0) ? MathFloor(crudo / paso) * paso : crudo;

      if(lotes < min) { lotes = min; aviso = TESIS_LOTE_MIN; }
      if(lotes > max) { lotes = max; aviso = TESIS_LOTE_MAX; }

      double margen = 0.0;
      ENUM_ORDER_TYPE tipo = compra ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
      if(OrderCalcMargin(tipo, simbolo, lotes, precio, margen)
         && margen > AccountInfoDouble(ACCOUNT_MARGIN_FREE))
         aviso = TESIS_SIN_MARGEN;

      return(NormalizeDouble(lotes, 2));
     }

   void EscribirPata(const int f, const TesisAperturaPar &op, const TesisPata &p)
     {
      int digitos = (int)SymbolInfoInteger(p.simbolo, SYMBOL_DIGITS);
      string aviso = (p.aviso != TESIS_SIN_AVISO) ? p.aviso : op.aviso;
      FileWrite(f,
                IntegerToString(op.n),
                p.simbolo,
                p.direccion,
                TimeToString(op.barra_ejecucion_entrada, TIME_DATE | TIME_MINUTES),
                DoubleToString(p.precio_entrada, digitos),
                TimeToString(op.barra_ejecucion_salida, TIME_DATE | TIME_MINUTES),
                DoubleToString(p.precio_salida, digitos),
                DoubleToString(p.tamano, 8),
                DoubleToString(p.lotes, 4),
                DoubleToString(p.beneficio, 2),
                DoubleToString(p.swap, 2),
                DoubleToString(p.comision, 2),
                aviso);
     }
  };
//+------------------------------------------------------------------+
