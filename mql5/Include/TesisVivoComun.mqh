//+------------------------------------------------------------------+
//| TesisVivoComun.mqh                                               |
//| Lo que comparten los arneses de cuenta real: parametros, envio   |
//| con reintentos, sesiones, capital asignado y estado del port.    |
//|                                                                  |
//| Fuente: decisions/0167 y la spec de factory-web                  |
//| docs/superpowers/specs/2026-10-03-ea-vivo-design.md.             |
//|                                                                  |
//| El armador (team_agent/mt5/ea_vivo.py) define antes de este      |
//| archivo QM_ID, QM_SIMBOLO_ESPERADO, QM_SIMBOLO_B_ESPERADO,       |
//| QM_PERIODO, QM_PERIODO_TEXTO y QM_FIRMA_ESTADO, y agrega al      |
//| final TesisEscribirEstado y TesisLeerEstado. Solo si se pide la  |
//| prueba del estado en el tester define ademas QM_PROBAR_ESTADO.   |
//|                                                                  |
//| NADA DE ESTO CAMBIA QUE OPERA LA ESTRATEGIA                      |
//|   Ni protecciones de cuenta, ni filtros, ni lotes fijos. Solo    |
//|   que cada orden que el backtest mandaria se mande, se llene y   |
//|   se cierre bien en una cuenta real.                             |
//+------------------------------------------------------------------+
#property strict

#include <Trade/Trade.mqh>

input double InpCapital = 0.0;
input int    InpDesvio  = 30;    // Desvio maximo de precio al ejecutar, en puntos

#define QM_CARPETA    "QuantModeling"
#define QM_REINTENTOS 3

void TesisEscribirEstado(const int f);
void TesisLeerEstado(const int f);

bool QmEsTester(void) { return(MQLInfoInteger(MQL_TESTER) != 0); }

//--- El magico sale del id de la estrategia, igual que en el arnes de
//--- verificacion (los ocho hexadecimales finales). Del id y no del nombre
//--- del programa: renombrar el archivo no cambia el magico.
ulong QmMagico(void)
  {
   string id = QM_ID;
   int largo = StringLen(id);
   if(largo < 8)
      return(590061);
   string cola = StringSubstr(id, largo - 8, 8);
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

bool QmOk(const uint rc)
  {
   return(rc == TRADE_RETCODE_DONE || rc == TRADE_RETCODE_DONE_PARTIAL || rc == TRADE_RETCODE_PLACED);
  }

//--- Errores que se resuelven solos reintentando: recotizacion, precio que
//--- se movio, sin cotizacion, demora, conexion, exceso de pedidos.
bool QmTransitorio(const uint rc)
  {
   return(rc == TRADE_RETCODE_REQUOTE || rc == TRADE_RETCODE_PRICE_CHANGED ||
          rc == TRADE_RETCODE_PRICE_OFF || rc == TRADE_RETCODE_TIMEOUT ||
          rc == TRADE_RETCODE_CONNECTION || rc == TRADE_RETCODE_TOO_MANY_REQUESTS ||
          rc == TRADE_RETCODE_LOCKED || rc == TRADE_RETCODE_REJECT);
  }

string QmRc(const uint rc) { return(IntegerToString((long)rc)); }

//--- Si una entrada que no salio espera dentro de su barra (se reintenta en
//--- los ticks siguientes) en vez de abandonarse. Ademas de lo transitorio,
//--- "mercado cerrado" (10018): un feriado que no esta en la tabla de
//--- sesiones pasa QmMercadoAbierto y lo rechaza el broker; tiene que
//--- esperar igual que cuando el chequeo dice cerrado. No va en
//--- QmTransitorio para no entrar en los reintentos con Sleep de QmEnviar.
//--- La espera termina con la barra (BarraNueva abandona la entrada).
bool QmEntradaEspera(const uint rc)
  {
   return(QmTransitorio(rc) || rc == TRADE_RETCODE_MARKET_CLOSED);
  }

string QmSinPermiso(void)
  {
   if(QmEsTester())
      return("");
   if(!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED))
      return("el trading algoritmico esta apagado en el terminal (boton Algo Trading)");
   if(!MQLInfoInteger(MQL_TRADE_ALLOWED))
      return("el EA no tiene permiso para operar (propiedades, pestana Comun)");
   if(!AccountInfoInteger(ACCOUNT_TRADE_EXPERT))
      return("la cuenta no permite operar con Expert Advisors");
   if(!AccountInfoInteger(ACCOUNT_TRADE_ALLOWED))
      return("la cuenta no permite operar (acceso de inversor?)");
   return("");
  }

//--- Si el simbolo acepta ordenes ahora, segun sus sesiones del servidor.
bool QmMercadoAbierto(const string simbolo)
  {
   if(SymbolInfoInteger(simbolo, SYMBOL_TRADE_MODE) == SYMBOL_TRADE_MODE_DISABLED)
      return(false);
   MqlDateTime t;
   TimeToStruct(TimeTradeServer(), t);
   int ahora = t.hour * 3600 + t.min * 60 + t.sec;
   datetime desde, hasta;
   for(uint i = 0; SymbolInfoSessionTrade(simbolo, (ENUM_DAY_OF_WEEK)t.day_of_week, i, desde, hasta); i++)
      if(ahora >= (int)desde && ahora < (int)hasta)
         return(true);
   return(false);
  }

//--- La posicion PROPIA (mismo simbolo y magico) del tipo pedido (BUY o SELL)
//--- actualmente abierta, sea de cobertura o de compensacion. Devuelve 0 si
//--- no hay. Reemplaza a `QmPosicionDelDeal`: un ticket de posicion
//--- sobrevive a un reinicio del terminal y a que el deal haya salido de la
//--- ventana de HistorySelect; el id de un deal no sirve para nada despues de
//--- eso. Los pares necesitan el tipo: la pata corta es SELL.
ulong QmPosicionPropiaTipo(const ulong magico, const string simbolo, const bool netting,
                           const ENUM_POSITION_TYPE tipo, double &volumen, double &precio, datetime &hora)
  {
   volumen = 0.0; precio = 0.0; hora = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t == 0 || PositionGetString(POSITION_SYMBOL) != simbolo)
         continue;
      if((ulong)PositionGetInteger(POSITION_MAGIC) != magico)
         continue;
      if(PositionGetInteger(POSITION_TYPE) != tipo)
         continue;
      volumen = PositionGetDouble(POSITION_VOLUME);
      precio  = PositionGetDouble(POSITION_PRICE_OPEN);
      hora    = (datetime)PositionGetInteger(POSITION_TIME);
      return(t);
     }
   return(0);
  }

//--- La de un instrumento: la estrategia es solo-largo (decisions/0061), asi
//--- que la posicion propia siempre es BUY.
ulong QmPosicionPropia(const ulong magico, const string simbolo, const bool netting,
                       double &volumen, double &precio, datetime &hora)
  {
   return(QmPosicionPropiaTipo(magico, simbolo, netting, POSITION_TYPE_BUY, volumen, precio, hora));
  }

//--- Limita un reintento a como mucho uno cada 5 segundos de reloj (no de
//--- barras), para no martillar al broker en cada tick de una misma barra
//--- mientras algo queda pendiente. En el tester no hay limite: cada tick
//--- del modelo "solo aperturas" ya es una oportunidad distinta y espaciada.
bool QmPuedeReintentar(uint &ultimo)
  {
   if(QmEsTester())
      return(true);
   uint ahora = GetTickCount();
   if(ultimo != 0 && ahora - ultimo < 5000)
      return(false);
   ultimo = ahora;
   return(true);
  }

bool QmEnviar(CTrade &trade, const bool compra, const string simbolo, const double lotes,
              const ulong magico, const bool netting, uint &rc)
  {
   rc = 0;
   for(int i = 0; i < QM_REINTENTOS; i++)
     {
      trade.SetTypeFillingBySymbol(simbolo);
      bool ok = compra ? trade.Buy(lotes, simbolo) : trade.Sell(lotes, simbolo);
      rc = trade.ResultRetcode();
      if(ok && QmOk(rc))
         return(true);
      if(!QmTransitorio(rc))
         return(false);
      //--- Un TIMEOUT o una CONNECTION no dicen si la orden llego a llenarse:
      //--- esperar PRIMERO y recien despues mirar si la posicion ya esta ahi.
      //--- Si se mira antes del Sleep, un llenado que llega durante la espera
      //--- no se detecta y la orden se reenvia igual, duplicando la entrada.
      Sleep(300);
      double v, p; datetime h;
      //--- Del tipo de la orden: una venta (pata corta de un par) busca SELL.
      if(QmPosicionPropiaTipo(magico, simbolo, netting, compra ? POSITION_TYPE_BUY : POSITION_TYPE_SELL,
                              v, p, h) != 0)
         return(true);
     }
   return(false);
  }

//--- Si la salida ya se cumplio entera: en cobertura, que el ticket ya no
//--- exista; en compensacion, que no quede posicion propia del tipo o que
//--- su volumen haya bajado todo lo vendido (`antes` - `vendido`). Un
//--- llenado parcial NO cumple la salida: deja el remanente abierto (F3).
//--- `queda` sale con el volumen propio que sigue abierto.
bool QmSalidaCumplida(const bool netting, const ulong ticket, const ulong magico, const string simbolo,
                      const ENUM_POSITION_TYPE tipo, const double antes, const double vendido, double &queda)
  {
   queda = 0.0;
   if(!netting)
     {
      if(!PositionSelectByTicket(ticket))
         return(true);
      queda = PositionGetDouble(POSITION_VOLUME);
      return(false);
     }
   double p; datetime h;
   if(QmPosicionPropiaTipo(magico, simbolo, netting, tipo, queda, p, h) == 0)
     {
      queda = 0.0;
      return(true);
     }
   double paso = SymbolInfoDouble(simbolo, SYMBOL_VOLUME_STEP);
   double tolerancia = (paso > 0.0) ? paso / 2.0 : 1e-8;
   return(queda <= antes - vendido + tolerancia);
  }

//--- Cierra SOLO la posicion propia. En cobertura, por ticket; en
//--- compensacion, con la orden opuesta por como mucho el volumen propio
//--- actual (nunca mas: eso invertiria la posicion) y dando la salida por
//--- hecha si ya no hay posicion propia del tipo que se cierra (BUY si
//--- `era_compra`, SELL si no: la pata corta de un par).
//--- Un envio aceptado cuenta como salida solo si la posicion ya no esta
//--- (cobertura) o su volumen bajo todo lo vendido (compensacion): un
//--- llenado parcial devuelve false con `nota` dicha, y el arnes deja la
//--- salida pendiente con el remanente (F3). El reintento se hace en el
//--- proximo intento del arnes, que vuelve a leer el volumen real, y no aca
//--- en el acto: un reenvio con la posicion todavia sin actualizar en el
//--- terminal venderia de mas.
bool QmCerrar(CTrade &trade, const bool netting, const ulong ticket, const ulong magico, const string simbolo,
              const bool era_compra, const double lotes, uint &rc, string &nota)
  {
   rc = 0;
   nota = "";
   ENUM_POSITION_TYPE tipo = era_compra ? POSITION_TYPE_BUY : POSITION_TYPE_SELL;
   for(int i = 0; i < QM_REINTENTOS; i++)
     {
      bool ok;
      double a_vender = lotes;
      double v = 0.0;
      if(netting)
        {
         double p; datetime h;
         if(QmPosicionPropiaTipo(magico, simbolo, netting, tipo, v, p, h) == 0)
            return(true);         // no hay posicion propia de ese tipo: la salida ya esta hecha
         a_vender = MathMin(lotes, v);
         trade.SetTypeFillingBySymbol(simbolo);
         ok = era_compra ? trade.Sell(a_vender, simbolo) : trade.Buy(a_vender, simbolo);
        }
      else
         ok = trade.PositionClose(ticket);
      rc = trade.ResultRetcode();
      if(ok && QmOk(rc))
        {
         //--- En el tester el llenado es entero e inmediato: se da por
         //--- hecha como siempre (la fidelidad se verifico asi).
         if(QmEsTester())
            return(true);
         //--- La lista de posiciones del terminal puede tardar en reflejar
         //--- el llenado: se mira hasta un segundo antes de llamarlo parcial.
         double queda = 0.0;
         for(int k = 0; k < 10; k++)
           {
            if(QmSalidaCumplida(netting, ticket, magico, simbolo, tipo, v, a_vender, queda))
               return(true);
            Sleep(100);
           }
         nota = StringFormat("cierre parcial en %s (codigo %s): quedan %.2f lotes abiertos; se reintenta",
                             simbolo, QmRc(rc), queda);
         return(false);
        }
      if(!QmTransitorio(rc))
         return(false);
      //--- Esperar PRIMERO: lo mismo que en QmEnviar, mirar antes del Sleep
      //--- puede no ver un cierre que llega durante la espera y reenviarlo.
      Sleep(300);
      double resto = 0.0;
      if(QmSalidaCumplida(netting, ticket, magico, simbolo, tipo, v, a_vender, resto))
         return(true);            // el cierre anterior se ejecuto pese al timeout/conexion
      //--- En compensacion, si el volumen bajo pero no todo lo vendido, el
      //--- intento se lleno en parte: queda pendiente con el remanente (no se
      //--- reenvia en el acto, ver arriba). Si no bajo nada, se reintenta.
      if(netting && resto < v)
        {
         nota = StringFormat("cierre parcial en %s tras un error transitorio (codigo %s): quedan %.2f lotes abiertos; "
                             "se reintenta", simbolo, QmRc(rc), resto);
         return(false);
        }
     }
   return(false);
  }

//--- Si la posicion propia del tipo pedido sigue abierta. Con ticket 0
//--- (nunca se pudo capturar, o se perdio) busca por simbolo, magico y tipo
//--- en vez de darla por cerrada: un ticket 0 NO es sinonimo de "no hay
//--- posicion" (ver C1). En compensacion siempre se busca asi: solo hay una
//--- posicion por simbolo y el ticket no la identifica.
bool QmPosicionExisteTipo(const bool netting, const ulong ticket, const string simbolo, const ulong magico,
                          const ENUM_POSITION_TYPE tipo)
  {
   if(netting || ticket == 0)
     {
      double v, p; datetime h;
      return(QmPosicionPropiaTipo(magico, simbolo, netting, tipo, v, p, h) != 0);
     }
   return(PositionSelectByTicket(ticket));
  }

bool QmPosicionExiste(const bool netting, const ulong ticket, const string simbolo, const ulong magico)
  {
   return(QmPosicionExisteTipo(netting, ticket, simbolo, magico, POSITION_TYPE_BUY));
  }

ulong QmPosicionDelDeal(const ulong deal)
  {
   if(deal == 0)
      return(0);
   if(!HistoryDealSelect(deal))
     {
      HistorySelect(TimeCurrent() - 7 * 86400, TimeCurrent() + 60);
      if(!HistoryDealSelect(deal))
         return(0);
     }
   return((ulong)HistoryDealGetInteger(deal, DEAL_POSITION_ID));
  }

//--- Resultado cerrado propio desde `desde`: beneficio, swap, comision y
//--- cargos de los deals de este magico en sus simbolos.
double QmResultadoDesde(const ulong magico, const string sim_a, const string sim_b, const datetime desde)
  {
   if(!HistorySelect(desde, TimeCurrent() + 60))
      return(0.0);
   double r = 0.0;
   for(int i = HistoryDealsTotal() - 1; i >= 0; i--)
     {
      ulong d = HistoryDealGetTicket(i);
      if(d == 0 || (ulong)HistoryDealGetInteger(d, DEAL_MAGIC) != magico)
         continue;
      string s = HistoryDealGetString(d, DEAL_SYMBOL);
      if(s != sim_a && s != sim_b)
         continue;
      r += HistoryDealGetDouble(d, DEAL_PROFIT) + HistoryDealGetDouble(d, DEAL_SWAP)
         + HistoryDealGetDouble(d, DEAL_COMMISSION) + HistoryDealGetDouble(d, DEAL_FEE);
     }
   return(r);
  }

//--- La misma regla que el arnes de verificacion (LotesAl100, LotesPara):
//--- el lote cuyo nocional se acerca por debajo al pedido, con el valor del
//--- tick del broker. Lo nuevo: si queda bajo el minimo, no alcanza el
//--- margen o redondea a 0, NO abre y dice por que. Si lo recorta al
//--- maximo del simbolo, abre con el maximo y `motivo` lo dice (el arnes lo
//--- muestra como evento): la estrategia queda con menos nocional que el
//--- de su backtest.
double QmLote(const string simbolo, const double precio, const double nocional, const bool compra, string &motivo)
  {
   motivo = "";
   double contrato = SymbolInfoDouble(simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
   if(precio <= 0.0 || contrato <= 0.0 || nocional <= 0.0)
     {
      motivo = "sin precio o sin capital";
      return(0.0);
     }
   double unidad = contrato;
   double ts = SymbolInfoDouble(simbolo, SYMBOL_TRADE_TICK_SIZE);
   double tv = SymbolInfoDouble(simbolo, SYMBOL_TRADE_TICK_VALUE);
   if(ts > 0.0 && tv > 0.0)
      unidad = tv / ts;
   double crudo = nocional / (precio * unidad);
   double paso  = SymbolInfoDouble(simbolo, SYMBOL_VOLUME_STEP);
   double min   = SymbolInfoDouble(simbolo, SYMBOL_VOLUME_MIN);
   double max   = SymbolInfoDouble(simbolo, SYMBOL_VOLUME_MAX);
   double lotes = (paso > 0.0) ? MathFloor(crudo / paso) * paso : crudo;
   if(lotes < min)
     {
      motivo = StringFormat("con %.2f de capital el lote de %s seria %.4f, menor al minimo %.2f",
                            nocional, simbolo, crudo, min);
      return(0.0);
     }
   if(lotes > max)
     {
      motivo = StringFormat("el lote de %s seria %.2f y se recorto al maximo del simbolo, %.2f",
                            simbolo, lotes, max);
      lotes = max;
     }
   double margen = 0.0;
   if(OrderCalcMargin(compra ? ORDER_TYPE_BUY : ORDER_TYPE_SELL, simbolo, lotes, precio, margen)
      && margen > AccountInfoDouble(ACCOUNT_MARGIN_FREE))
     {
      motivo = StringFormat("margen libre insuficiente para %.2f lotes de %s", lotes, simbolo);
      return(0.0);
     }
   double normalizado = NormalizeDouble(lotes, 2);
   if(normalizado <= 0.0)
     {
      motivo = "el lote redondeado a 2 decimales queda en 0";
      return(0.0);
     }
   return(normalizado);
  }

//--- El capital asignado y desde cuando rige. Cambiar InpCapital fija una
//--- base nueva (un rebalanceo); el mismo valor despues de un reinicio sigue
//--- la base guardada. Se guarda en un archivo y no en una variable global
//--- del terminal, porque esas se borran a las cuatro semanas sin uso.
class CQmCapital
  {
private:
   double   m_capital;
   datetime m_desde;
   bool     m_nueva;
public:
   void Fijar(const string archivo, const double capital)
     {
      m_capital = capital;
      m_desde   = TimeCurrent();
      m_nueva   = true;
      if(QmEsTester())
         return;                // en el tester, la base es el inicio de la corrida
      int f = FileOpen(archivo, FILE_READ | FILE_BIN);
      if(f != INVALID_HANDLE)
        {
         double guardado = FileReadDouble(f);
         datetime desde  = (datetime)FileReadLong(f);
         FileClose(f);
         if(MathAbs(guardado - capital) < 0.005 && desde > 0)
           {
            m_desde = desde;
            m_nueva = false;
            return;
           }
        }
      //--- Escritura atomica, igual que el estado: un corte a mitad no deja
      //--- un archivo de capital a medio escribir.
      string temporal = archivo + ".tmp";
      f = FileOpen(temporal, FILE_WRITE | FILE_BIN);
      if(f == INVALID_HANDLE)
        {
         Print("QuantModeling: no se pudo guardar el capital asignado, error ", GetLastError());
         return;
        }
      FileWriteDouble(f, capital);
      FileWriteLong(f, (long)m_desde);
      FileClose(f);
      if(!FileMove(temporal, 0, archivo, FILE_REWRITE))
         Print("QuantModeling: no se pudo reemplazar el capital asignado, error ", GetLastError());
     }
   double   Capital(void) const { return(m_capital); }
   datetime Desde(void)   const { return(m_desde); }
   bool     Nueva(void)   const { return(m_nueva); }
  };

string QmArchivo(const string tipo, const ulong magico)
  {
   return(QM_CARPETA + "\\" + tipo + "_" + IntegerToString((long)magico) + "_" + _Symbol + ".bin");
  }

//--- El estado del port despues de procesar `barra`, mas si el arnes tenia un
//--- cierre reintentandose en ese momento. Se escribe a un temporal y se
//--- reemplaza, para que un corte a mitad no deje un archivo roto. En el
//--- tester no: su carpeta persiste entre corridas. La firma lleva un
//--- prefijo de version ("v2|...") para que un archivo del formato anterior
//--- (sin `salida_pendiente`) se ignore en vez de leerse corrido.
//--- `prueba` (solo el modo QM_PROBAR_ESTADO) escribe tambien en el tester,
//--- en la carpeta comun.
void QmGuardarEstado(const string archivo, const datetime barra, const bool salida_pendiente,
                     const bool prueba = false)
  {
   if((QmEsTester() && !prueba) || barra <= 0)
      return;
   int comun = prueba ? FILE_COMMON : 0;
   string temporal = archivo + ".tmp";
   int f = FileOpen(temporal, FILE_WRITE | FILE_BIN | comun);
   if(f == INVALID_HANDLE)
     {
      Print("QuantModeling: no se pudo guardar el estado, error ", GetLastError());
      return;
     }
   string firma = "v2|" + QM_FIRMA_ESTADO;
   FileWriteInteger(f, StringLen(firma));
   if(StringLen(firma) > 0)
      FileWriteString(f, firma);
   FileWriteLong(f, (long)barra);
   FileWriteInteger(f, salida_pendiente ? 1 : 0);
   TesisEscribirEstado(f);
   FileClose(f);
   if(!FileMove(temporal, comun, archivo, FILE_REWRITE | comun))
      Print("QuantModeling: no se pudo reemplazar el estado, error ", GetLastError());
  }

//--- Devuelve la barra que se habia procesado, o 0 si no hay estado valido.
//--- `salida_pendiente` sale en true si al guardar quedaba un cierre
//--- reintentandose (y hay que retomarlo si la posicion sigue abierta).
//--- `prueba`: como en QmGuardarEstado.
datetime QmLeerEstado(const string archivo, bool &salida_pendiente, const bool prueba = false)
  {
   salida_pendiente = false;
   int comun = prueba ? FILE_COMMON : 0;
   if((QmEsTester() && !prueba) || !FileIsExist(archivo, comun))
      return(0);
   int f = FileOpen(archivo, FILE_READ | FILE_BIN | comun);
   if(f == INVALID_HANDLE)
      return(0);
   int largo = FileReadInteger(f);
   string firma = (largo > 0 && largo < 100000) ? FileReadString(f, largo) : "";
   if(firma != "v2|" + QM_FIRMA_ESTADO)
     {
      FileClose(f);
      Print("QuantModeling: el estado guardado es de otra version del EA y se ignora");
      return(0);
     }
   datetime barra = (datetime)FileReadLong(f);
   salida_pendiente = (FileReadInteger(f) != 0);
   TesisLeerEstado(f);
   FileClose(f);
   return(barra);
  }

#ifdef QM_PROBAR_ESTADO
//--- MODO DE PRUEBA DEL ESTADO (F2). Solo existe si el armador definio
//--- QM_PROBAR_ESTADO (armar_ea_vivo(..., probar_estado=True)) y solo actua
//--- en el tester: cada QM_PROBAR_ESTADO barras procesadas, el arnes escribe
//--- el estado con QmGuardarEstado, lo vuelve a leer con QmLeerEstado sobre
//--- las MISMAS variables del port y lo escribe otra vez. Los dos archivos
//--- tienen que ser iguales byte a byte, y la corrida tiene que seguir dando
//--- las mismas operaciones que la verificacion (si leer cambiara algo del
//--- port, las operaciones se moverian). El resultado va a
//--- <QM_ID>_probar_estado.txt en la carpeta comun, que lee fidelidad_vivo.
bool QmBytesComunes(const string archivo, uchar &bytes[])
  {
   ArrayResize(bytes, 0);
   int f = FileOpen(archivo, FILE_READ | FILE_BIN | FILE_COMMON);
   if(f == INVALID_HANDLE)
      return(false);
   int n = (int)FileSize(f);
   uint leidos = 0;
   if(n > 0 && ArrayResize(bytes, n) == n)
      leidos = FileReadArray(f, bytes, 0, n);
   FileClose(f);
   return((int)leidos == n);
  }

//--- "" si la ida y vuelta del estado dejo todo igual; si no, por que.
string QmProbarEstado(const datetime barra, const bool salida_pendiente)
  {
   string a = QM_CARPETA + "\\prueba_" + QM_ID + "_a.bin";
   string b = QM_CARPETA + "\\prueba_" + QM_ID + "_b.bin";
   FolderCreate(QM_CARPETA, FILE_COMMON);
   FileDelete(a, FILE_COMMON);
   FileDelete(b, FILE_COMMON);
   QmGuardarEstado(a, barra, salida_pendiente, true);
   bool pendiente_leida = !salida_pendiente;
   datetime leida = QmLeerEstado(a, pendiente_leida, true);
   if(leida != barra)
      return("la barra leida (" + TimeToString(leida) + ") no es la escrita (" + TimeToString(barra) + ")");
   if(pendiente_leida != salida_pendiente)
      return("la salida pendiente leida no es la escrita");
   QmGuardarEstado(b, leida, pendiente_leida, true);
   uchar x[], y[];
   if(!QmBytesComunes(a, x) || !QmBytesComunes(b, y))
      return("no se pudieron leer los archivos de la prueba");
   if(ArraySize(x) != ArraySize(y))
      return(StringFormat("los dos archivos miden %d y %d bytes", ArraySize(x), ArraySize(y)));
   for(int i = 0; i < ArraySize(x); i++)
      if(x[i] != y[i])
         return(StringFormat("los dos archivos difieren en el byte %d de %d", i, ArraySize(x)));
   return("");
  }

//--- Una linea "pruebas=N" y una "falla=<la primera, o vacio>".
void QmEscribirPruebaEstado(const int pruebas, const string falla)
  {
   string archivo = QM_ID + "_probar_estado.txt";
   int f = FileOpen(archivo, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(f == INVALID_HANDLE)
     {
      Print("QuantModeling: no se pudo escribir ", archivo, " error ", GetLastError());
      return;
     }
   FileWriteString(f, "pruebas=" + IntegerToString(pruebas) + "\r\n");
   FileWriteString(f, "falla=" + falla + "\r\n");
   FileClose(f);
   Print("QuantModeling: prueba del estado, ", pruebas, " idas y vueltas",
         falla == "" ? ", todas iguales" : ", FALLA: " + falla);
  }
#endif

//--- Bloqueos FIJOS desde Inicio: timeframe equivocado o sin capital
//--- cargado. Una posicion ya retomada se puede seguir gestionando igual
//--- (ver CTesisArnes::BarraNueva, que solo se frena por completo con el
//--- timeframe equivocado). El modo del simbolo NO va aca: eso se revisa en
//--- cada intento de apertura (QmSimboloCerrado), no una sola vez al
//--- arrancar.
string QmBloqueoInicial(void)
  {
   if(_Period != QM_PERIODO)
      return("este EA va en un grafico " + QM_PERIODO_TEXTO + ": cambia el timeframe del grafico");
   if(InpCapital <= 0.0)
      return("carga el capital asignado en la pestana Entradas del EA (InpCapital)");
   return("");
  }

//--- A diferencia de QmBloqueoInicial (fijo desde Inicio), esto se revisa en
//--- cada intento de apertura: un simbolo que todavia no estaba listo en
//--- OnInit, o que el broker pasa a solo-cierre mas tarde, se detecta igual.
string QmSimboloCerrado(const string simbolo)
  {
   long modo = SymbolInfoInteger(simbolo, SYMBOL_TRADE_MODE);
   if(modo == SYMBOL_TRADE_MODE_DISABLED || modo == SYMBOL_TRADE_MODE_CLOSEONLY)
      return("el broker no permite abrir en este simbolo");
   return("");
  }

//--- Compara sin el sufijo del broker: MSFT.NAS en IC Markets es MSFT en otros.
string QmAvisoSimbolo(const string simbolo, const string esperado)
  {
   string s = simbolo, e = esperado;
   StringToUpper(s);
   StringToUpper(e);
   int punto = StringFind(e, ".");
   if(punto > 0)
      e = StringSubstr(e, 0, punto);
   if(e == "" || StringFind(s, e) >= 0)
      return("");
   return("el grafico es " + simbolo + " y esta estrategia es de " + esperado
          + " (nombre de IC Markets): revisa que sea el mismo instrumento");
  }
//+------------------------------------------------------------------+
