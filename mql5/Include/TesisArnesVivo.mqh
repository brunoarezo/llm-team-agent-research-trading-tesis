//+------------------------------------------------------------------+
//| TesisArnesVivo.mqh                                               |
//| El arnes de cuenta real de los ports de un instrumento.          |
//|                                                                  |
//| MISMA CLASE Y MISMA API QUE TesisArnes.mqh                       |
//|   El port no cambia: solo incluye este arnes en lugar del de     |
//|   verificacion. Misma semantica: decide con la barra 1 cerrada   |
//|   y ejecuta a mercado en la apertura de la barra 0. Solo largos  |
//|   (decisions/0061). Una posicion a la vez.                       |
//|                                                                  |
//| LO NUEVO ES SOLO LA EJECUCION (decisions/0167)                   |
//|   Lee la respuesta del broker y reintenta lo transitorio. Una    |
//|   entrada que no se ejecuta en su barra se abandona (el backtest |
//|   solo entra en la apertura); una salida se reintenta hasta      |
//|   cerrar. Lote sobre la equity propia de la estrategia. Retoma   |
//|   su posicion y el estado del port despues de un reinicio.       |
//|                                                                  |
//| EL ESTADO SE GUARDA RECIEN TERMINADA LA BARRA                    |
//|   BarraNueva() avisa al port que hay barra nueva, pero el port   |
//|   recien actualiza sus variables DESPUES de que BarraNueva()     |
//|   retorna. Guardar el estado ADENTRO de esa llamada guardaria    |
//|   siempre el estado de la barra anterior con la etiqueta de la   |
//|   actual. Por eso se marca "sucio" y se guarda al EMPEZAR la     |
//|   proxima llamada (mismo tick siguiente, misma barra u otra) y   |
//|   en Fin().                                                      |
//|                                                                  |
//| Y SE LEE EN EL PRIMER BarraNueva(), NO EN Inicio()               |
//|   Algunos ports siguen inicializando variables en OnInit despues |
//|   de llamar a Inicio(): leerlo ahi lo dejaria pisado.            |
//|                                                                  |
//| EN EL TESTER escribe <QM_ID>_vivo.csv en Common Files con el     |
//| formato del arnes de verificacion, para la prueba de fidelidad.  |
//+------------------------------------------------------------------+
#property strict

#include <TesisVivoComun.mqh>

#define TESIS_SIN_AVISO       ""
#define TESIS_CIERRE_DIFERIDO "el cierre fue rechazado y se reintento en barras posteriores"

struct TesisOperacion
  {
   int      n;
   datetime barra_ejecucion_entrada;
   double   precio_entrada;
   datetime barra_ejecucion_salida;
   double   precio_salida;
   double   tamano;
   double   lotes;
   double   beneficio;
   double   swap;
   double   comision;
   string   aviso;
  };

class CTesisArnes
  {
private:
   CTrade         m_trade;
   CQmCapital     m_capital;
   string         m_simbolo;
   ulong          m_magico;
   bool           m_netting;
   string         m_archivo_estado;
   string         m_bloqueo;
   bool           m_timeframe_incorrecto;
   bool           m_esperar_primera;
   string         m_aviso;
   string         m_evento;
   string         m_evento_impreso;
   datetime       m_hora_impreso;
   datetime       m_ultima_barra;
   bool           m_estado_sucio;
   bool           m_abierto;
   ulong          m_ticket;
   double         m_lotes;
   double         m_precio_entrada;
   datetime       m_hora_entrada;
   double         m_ultimo_lote;
   bool           m_entrada_pendiente;
   datetime       m_barra_entrada;
   uint           m_ultimo_reintento_entrada;
   bool           m_salida_pendiente;
   uint           m_ultimo_reintento_salida;
   uint           m_ultimo_mantenimiento;
   bool           m_restaurar;
   bool           m_sin_estado;
   string         m_csv;
   TesisOperacion m_ops[];
   int            m_n_ops;
   TesisOperacion m_actual;
#ifdef QM_PROBAR_ESTADO
   int            m_procesadas;
   int            m_proxima_prueba;
   int            m_pruebas;
   string         m_prueba_falla;
#endif

public:
                  CTesisArnes(void): m_timeframe_incorrecto(false), m_esperar_primera(false), m_hora_impreso(0),
                                     m_ultima_barra(0), m_restaurar(false), m_sin_estado(false),
                                     m_estado_sucio(false), m_abierto(false), m_ticket(0), m_lotes(0.0),
                                     m_precio_entrada(0.0), m_hora_entrada(0), m_ultimo_lote(0.0),
                                     m_entrada_pendiente(false), m_barra_entrada(0), m_ultimo_reintento_entrada(0),
                                     m_salida_pendiente(false), m_ultimo_reintento_salida(0),
                                     m_ultimo_mantenimiento(0), m_n_ops(0) {}

   //--- Misma firma que el de verificacion. `desde`, `hasta` y `csv` no se
   //--- usan: en vivo no hay ventana de fechas ni CSV.
   void Inicio(const string simbolo, const datetime desde, const datetime hasta, const string csv)
     {
      m_simbolo = simbolo;
      m_magico  = QmMagico();
      m_netting = (AccountInfoInteger(ACCOUNT_MARGIN_MODE) != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING);
      m_csv     = QM_ID + "_vivo.csv";
      m_trade.SetExpertMagicNumber(m_magico);
      m_trade.SetTypeFillingBySymbol(simbolo);
      m_trade.SetDeviationInPoints(InpDesvio);
      m_trade.LogLevel(LOG_LEVEL_ERRORS);
      m_bloqueo               = QmBloqueoInicial();
      m_timeframe_incorrecto  = (_Period != QM_PERIODO);
      m_aviso   = QmAvisoSimbolo(simbolo, QM_SIMBOLO_ESPERADO);
      if(m_netting)
        {
         string av = "cuenta de compensacion (netting): no pongas otro EA en este simbolo";
         m_aviso = (m_aviso == "") ? av : (m_aviso + " | " + av);
        }
      m_capital.Fijar(QmArchivo("capital", m_magico), InpCapital);
      if(InpCapital > 0.0)
         Evento(m_capital.Nueva() ? StringFormat("capital asignado %.2f desde ahora", InpCapital)
                                  : StringFormat("capital asignado %.2f desde %s", InpCapital,
                                                 TimeToString(m_capital.Desde(), TIME_DATE | TIME_MINUTES)));
      Retomar();
      m_archivo_estado = QmArchivo("estado", m_magico);
#ifdef QM_PROBAR_ESTADO
      m_procesadas     = 0;
      m_proxima_prueba = QM_PROBAR_ESTADO;
      m_pruebas        = 0;
      m_prueba_falla   = "";
#endif
      //--- En el tester m_ultima_barra arranca en 0 a proposito (la base es el
      //--- inicio de la corrida) y NO activa la espera de la primera barra: el
      //--- arnes de verificacion procesa esa primera barra ya en el primer
      //--- tick (TesisArnes.mqh), y BarraNueva mas abajo hace lo mismo cuando
      //--- m_esperar_primera queda en false.
      if(QmEsTester())
         m_ultima_barra = 0;
      else
        {
         //--- Como si no hubiera estado: espera la apertura de la proxima
         //--- barra (o, sin historia todavia, la toma como vista en cuanto
         //--- aparezca). El estado guardado NO se lee aca (F1): el port sigue
         //--- inicializando sus variables en OnInit DESPUES de llamar a
         //--- Inicio (ArrayInitialize de su cola, por ejemplo) y borraria lo
         //--- restaurado. Se lee al empezar el primer BarraNueva (Restaurar).
         datetime actual = (datetime)SeriesInfoInteger(simbolo, _Period, SERIES_LASTBAR_DATE);
         m_ultima_barra = actual;
         if(actual == 0)
            m_esperar_primera = true;
         m_restaurar = true;
        }
      Panel();
     }

   ulong MagicoDelNombre(void) { return(QmMagico()); }

   //--- Verdadero una sola vez por barra, en su apertura. Los demas ticks
   //--- reintentan lo pendiente: el port llama a esto en cada tick.
   bool BarraNueva(void)
     {
      //--- Lo primero de todo, una sola vez: el estado guardado, ya con
      //--- OnInit del port terminado (F1). Nunca en el tester.
      if(m_restaurar)
         Restaurar();
      //--- Con el timeframe equivocado el port no procesa nada: los indices de
      //--- barra no significan lo que el port cree que significan. Lo que no
      //--- usa indices (ver si la posicion desaparecio y reintentar un cierre
      //--- pendiente) sigue corriendo.
      if(m_timeframe_incorrecto)
        {
         if(QmPuedeReintentar(m_ultimo_mantenimiento))
            Sincronizar();
         if(m_salida_pendiente && QmPuedeReintentar(m_ultimo_reintento_salida))
            ReintentarCierre();
         return(false);
        }
      //--- El estado que quedo "sucio" en la llamada anterior (el port ya
      //--- termino de procesar esa barra) se guarda ahora, al principio de
      //--- esta.
      if(m_estado_sucio)
        {
         QmGuardarEstado(m_archivo_estado, m_ultima_barra, m_salida_pendiente);
         m_estado_sucio = false;
#ifdef QM_PROBAR_ESTADO
         if(QmEsTester() && m_procesadas >= m_proxima_prueba)
           {
            m_proxima_prueba += QM_PROBAR_ESTADO;
            m_pruebas++;
            string r = QmProbarEstado(m_ultima_barra, m_salida_pendiente);
            if(r != "" && m_prueba_falla == "")
               m_prueba_falla = TimeToString(m_ultima_barra, TIME_DATE | TIME_MINUTES) + ": " + r;
           }
#endif
        }
      if(m_esperar_primera)
        {
         datetime primera = (datetime)SeriesInfoInteger(m_simbolo, _Period, SERIES_LASTBAR_DATE);
         if(primera == 0)
            return(false);              // todavia no hay historia cargada en el terminal
         m_ultima_barra    = primera;   // la toma como ya vista: recien la proxima dispara el procesamiento
         m_esperar_primera = false;
         return(false);
        }
      datetime actual = (datetime)SeriesInfoInteger(m_simbolo, _Period, SERIES_LASTBAR_DATE);
      bool nueva = (actual != m_ultima_barra);
      if(nueva)
        {
         if(m_entrada_pendiente)
           {
            m_entrada_pendiente = false;
            Evento("entrada abandonada: no se pudo ejecutar en la barra de "
                   + TimeToString(m_barra_entrada, TIME_DATE | TIME_MINUTES));
           }
         m_ultima_barra = actual;
         Sincronizar();
         Barrer();
        }
      //--- El reintento de salida va DESPUES de la transicion de barra: si un
      //--- cierre se arrastra a la barra nueva, se archiva con la barra
      //--- correcta (I3), no con la que ya quedo vieja.
      if(m_salida_pendiente && QmPuedeReintentar(m_ultimo_reintento_salida))
         ReintentarCierre();
      if(!nueva)
        {
         if(m_entrada_pendiente && QmPuedeReintentar(m_ultimo_reintento_entrada))
            IntentarEntrada();
         return(false);
        }
      Panel();
      m_estado_sucio = true;
#ifdef QM_PROBAR_ESTADO
      m_procesadas++;
#endif
      return(true);
     }

   bool     EnVentana(void)        { return(true); }
   bool     Abierto(void) const    { return(m_abierto); }
   datetime BarraActual(void) const { return(m_ultima_barra); }
   double   PrecioEntrada(void) const { return(m_precio_entrada); }
   datetime HoraEntrada(void) const { return(m_hora_entrada); }

   bool AbrirLargo(void)
     {
      if(m_abierto || m_salida_pendiente)
         return(false);
      if(m_bloqueo != "")
        {
         Evento("no abre: " + m_bloqueo);
         return(false);
        }
      string cerrado = QmSimboloCerrado(m_simbolo);
      if(cerrado != "")
        {
         Evento("no abre: " + cerrado);
         return(false);
        }
      string permiso = QmSinPermiso();
      if(permiso != "")
        {
         Evento("no abre: " + permiso);
         return(false);
        }
      m_barra_entrada = m_ultima_barra;
      return(IntentarEntrada());
     }

   bool Cerrar(void)
     {
      if(!m_abierto)
         return(false);
      if(CerrarPropia())
        {
         Archivar();
         return(true);
        }
      m_salida_pendiente = true;
      m_estado_sucio     = true;
      if(QmEsTester())
         m_actual.aviso = TESIS_CIERRE_DIFERIDO;
      Evento("el cierre no se ejecuto: se reintenta en cada tick hasta cerrar");
      return(false);
     }

   void Fin(void)
     {
      if(QmEsTester())
        {
         EscribirDiario();
#ifdef QM_PROBAR_ESTADO
         QmEscribirPruebaEstado(m_pruebas, m_prueba_falla);
#endif
         return;
        }
      //--- Si nunca llego un tick (un fin de semana, o se cambiaron las
      //--- entradas antes de que abra el mercado), el estado guardado todavia
      //--- no se leyo: guardar ahora lo pisaria con las variables recien
      //--- inicializadas del port. El archivo queda como estaba.
      if(!m_timeframe_incorrecto && !m_restaurar)
         QmGuardarEstado(m_archivo_estado, m_ultima_barra, m_salida_pendiente);
      Comment("");
     }

private:
   //--- El estado guardado, al empezar el primer BarraNueva (F1). Con estado
   //--- valido, la barra guardada pasa a ser la ultima vista (y no se espera
   //--- la primera barra), igual que cuando se leia en Inicio. Sin estado
   //--- valido y con una posicion retomada, si el port guarda variables
   //--- (firma no vacia), su salida puede depender de lo que se perdio: el
   //--- panel lo dice mientras esa posicion siga abierta (F6).
   void Restaurar(void)
     {
      m_restaurar = false;
      bool salida_guardada = false;
      datetime guardada = QmLeerEstado(m_archivo_estado, salida_guardada);
      if(guardada > 0)
        {
         datetime actual = (datetime)SeriesInfoInteger(m_simbolo, _Period, SERIES_LASTBAR_DATE);
         m_ultima_barra    = guardada;
         m_esperar_primera = false;
         int faltan = (actual > guardada) ? Bars(m_simbolo, _Period, guardada, actual) - 2 : 0;
         Evento(faltan > 0 ? StringFormat("retomo el estado de la estrategia; estuvo apagado %d barras, que no se procesaron", faltan)
                           : "retomo el estado de la estrategia");
         if(salida_guardada && m_abierto)
            m_salida_pendiente = true;   // habia un cierre reintentandose y la posicion sigue abierta
         return;
        }
      if(m_abierto && !m_salida_pendiente && StringLen(QM_FIRMA_ESTADO) > 0)
        {
         m_sin_estado = true;
         Evento("posicion retomada sin el estado de la estrategia");
        }
     }

   bool IntentarEntrada(void)
     {
      //--- Si ya hay una posicion propia (un intento anterior se ejecuto pese
      //--- a un timeout o corte), se adopta en vez de mandar otra compra (I5).
      double vol0 = 0.0, pr0 = 0.0; datetime hr0 = 0;
      ulong ticket0 = QmPosicionPropia(m_magico, m_simbolo, m_netting, vol0, pr0, hr0);
      if(ticket0 != 0)
        {
         m_entrada_pendiente = false;
         m_ticket            = ticket0;
         m_lotes             = vol0;
         m_precio_entrada    = pr0;
         m_hora_entrada      = hr0;
         m_ultimo_lote       = m_lotes;
         m_abierto           = true;
         m_estado_sucio      = true;
         if(QmEsTester())
           {
            m_actual.n                       = m_n_ops;
            m_actual.barra_ejecucion_entrada = m_ultima_barra;
            m_actual.precio_entrada          = pr0;
            m_actual.lotes                   = vol0;
            m_actual.tamano                  = vol0 * SymbolInfoDouble(m_simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
            m_actual.aviso                   = TESIS_SIN_AVISO;
            m_actual.beneficio = 0.0; m_actual.swap = 0.0; m_actual.comision = 0.0;
           }
         Evento(StringFormat("ya tenia posicion abierta: adopta %.2f lotes a %s", m_lotes,
                             DoubleToString(m_precio_entrada, _Digits)));
         return(true);
        }
      if(!QmMercadoAbierto(m_simbolo))
        {
         m_entrada_pendiente = true;
         Evento("mercado cerrado: la entrada espera dentro de esta barra");
         return(false);
        }
      string motivo = "";
      double precio = SymbolInfoDouble(m_simbolo, SYMBOL_ASK);
      double equity = m_capital.Capital() + QmResultadoDesde(m_magico, m_simbolo, "", m_capital.Desde());
      double lotes  = QmLote(m_simbolo, precio, equity, true, motivo);
      if(lotes <= 0.0)
        {
         m_entrada_pendiente = false;
         Evento("no abre: " + motivo);
         return(false);
        }
      if(motivo != "")
         Evento(motivo);           // abre, pero con el lote recortado al maximo del simbolo
      uint rc = 0;
      if(!QmEnviar(m_trade, true, m_simbolo, lotes, m_magico, m_netting, rc))
        {
         m_entrada_pendiente = QmEntradaEspera(rc);
         Evento("la compra no se ejecuto (codigo " + QmRc(rc) + ")"
                + (m_entrada_pendiente ? ": se reintenta dentro de esta barra" : ""));
         return(false);
        }
      m_entrada_pendiente = false;
      //--- El ticket, el volumen y el precio salen de la posicion real, no de
      //--- ResultVolume/ResultPrice (C1): en cobertura, ResultOrder() YA es el
      //--- ticket de la posicion que esa orden abrio; si no se puede
      //--- seleccionar, se busca por simbolo y magico. En compensacion no hay
      //--- "ticket de posicion" por orden: siempre se busca asi.
      double vol = 0.0, pr = 0.0; datetime hr = 0;
      if(m_netting)
         m_ticket = QmPosicionPropia(m_magico, m_simbolo, m_netting, vol, pr, hr);
      else
        {
         m_ticket = m_trade.ResultOrder();
         if(m_ticket == 0 || !PositionSelectByTicket(m_ticket))
            m_ticket = QmPosicionPropia(m_magico, m_simbolo, m_netting, vol, pr, hr);
         else
           {
            vol = PositionGetDouble(POSITION_VOLUME);
            pr  = PositionGetDouble(POSITION_PRICE_OPEN);
            hr  = (datetime)PositionGetInteger(POSITION_TIME);
           }
        }
      if(m_ticket != 0)
        {
         m_lotes          = vol;
         m_precio_entrada = pr;
         m_hora_entrada   = hr;
        }
      else
        {
         //--- No deberia pasar: la orden se confirmo pero no se encuentra la
         //--- posicion. Se usa lo que devolvio la orden para no quedar en 0.
         m_lotes          = m_trade.ResultVolume();
         m_precio_entrada = m_trade.ResultPrice();
         m_hora_entrada   = TimeCurrent();
        }
      m_ultimo_lote  = m_lotes;
      m_abierto      = true;
      m_estado_sucio = true;
      if(QmEsTester())
        {
         //--- El diario de fidelidad sigue con ResultPrice/ResultVolume
         //--- directos, igual que antes de C1, para no mover la comparacion
         //--- contra el arnes de verificacion.
         m_actual.n                       = m_n_ops;
         m_actual.barra_ejecucion_entrada = m_ultima_barra;
         m_actual.precio_entrada          = m_trade.ResultPrice();
         m_actual.lotes                   = m_trade.ResultVolume();
         m_actual.tamano                  = m_trade.ResultVolume() * SymbolInfoDouble(m_simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
         m_actual.aviso                   = TESIS_SIN_AVISO;
         m_actual.beneficio = 0.0; m_actual.swap = 0.0; m_actual.comision = 0.0;
         SumarDeal(m_trade.ResultDeal(), m_actual.beneficio, m_actual.swap, m_actual.comision);
        }
      Evento(StringFormat("compro %.2f lotes a %s", m_lotes, DoubleToString(m_precio_entrada, _Digits)));
      return(true);
     }

   bool CerrarPropia(void)
     {
      //--- Un ticket 0 en cobertura (orfanado por una corrida vieja, o por no
      //--- haberse podido capturar) se repara antes de intentar cerrar: sin
      //--- esto, PositionClose(0) fallaria siempre y la posicion quedaria sin
      //--- poder cerrarse nunca (C1).
      if(!m_netting && m_ticket == 0)
        {
         double v, p; datetime h;
         m_ticket = QmPosicionPropia(m_magico, m_simbolo, m_netting, v, p, h);
        }
      if(!QmPosicionExiste(m_netting, m_ticket, m_simbolo, m_magico))
         return(true);                 // ya no estaba: se da por cerrada
      if(!QmMercadoAbierto(m_simbolo))
         return(false);
      uint rc = 0;
      string nota = "";
      if(QmCerrar(m_trade, m_netting, m_ticket, m_magico, m_simbolo, true, m_lotes, rc, nota))
         return(true);
      Evento(nota != "" ? nota : "el cierre fue rechazado (codigo " + QmRc(rc) + ")");
      return(false);
     }

   void ReintentarCierre(void)
     {
      if(!m_abierto)
        {
         m_salida_pendiente = false;
         m_estado_sucio     = true;
         return;
        }
      if(CerrarPropia())
         Archivar();
     }

   //--- Si la posicion propia desaparecio (cerrada a mano o por stop out), el
   //--- arnes queda plano para no mandar ordenes sobre algo que ya no existe.
   void Sincronizar(void)
     {
      if(QmEsTester() || !m_abierto || m_salida_pendiente)
         return;
      if(!QmPosicionExiste(m_netting, m_ticket, m_simbolo, m_magico))
        {
         m_abierto      = false;
         m_ticket       = 0;
         m_estado_sucio = true;
         m_sin_estado   = false;
         Evento("la posicion ya no estaba abierta (cerrada fuera del EA): queda sin posicion");
        }
     }

   void Retomar(void)
     {
      double vol = 0.0, pr = 0.0; datetime hr = 0;
      ulong t = QmPosicionPropia(m_magico, m_simbolo, m_netting, vol, pr, hr);
      if(t == 0)
         return;
      m_ticket         = t;
      m_lotes          = vol;
      m_precio_entrada = pr;
      m_hora_entrada   = hr;
      m_ultimo_lote    = m_lotes;
      m_abierto        = true;
      Evento(StringFormat("retomo su posicion abierta: %.2f lotes a %s", m_lotes,
                          DoubleToString(m_precio_entrada, _Digits)));
     }

   //--- En cada barra nueva SIN posicion (solo en vivo): una compra que se
   //--- lleno tarde (timeout, corte) no queda sin gestionar. Se adopta.
   void Barrer(void)
     {
      if(QmEsTester() || m_abierto || m_salida_pendiente)
         return;
      double vol = 0.0, pr = 0.0; datetime hr = 0;
      ulong t = QmPosicionPropia(m_magico, m_simbolo, m_netting, vol, pr, hr);
      if(t == 0)
         return;
      m_ticket         = t;
      m_lotes          = vol;
      m_precio_entrada = pr;
      m_hora_entrada   = hr;
      m_ultimo_lote    = m_lotes;
      m_abierto        = true;
      m_estado_sucio   = true;
      Evento(StringFormat("encontro una posicion propia abierta estando sin posicion (una orden que se lleno tarde): "
                          "la adopta, %.2f lotes a %s", m_lotes, DoubleToString(m_precio_entrada, _Digits)));
     }

   void Archivar(void)
     {
      if(QmEsTester())
        {
         m_actual.barra_ejecucion_salida = m_ultima_barra;
         if(m_trade.ResultPrice() > 0.0)
            m_actual.precio_salida = m_trade.ResultPrice();
         SumarDeal(m_trade.ResultDeal(), m_actual.beneficio, m_actual.swap, m_actual.comision);
         ArrayResize(m_ops, m_n_ops + 1);
         m_ops[m_n_ops] = m_actual;
         m_n_ops++;
        }
      m_abierto          = false;
      m_salida_pendiente = false;
      m_ticket           = 0;
      m_estado_sucio     = true;
      m_sin_estado       = false;
      Evento("cerro la posicion");
     }

   void SumarDeal(const ulong ticket, double &beneficio, double &swap, double &comision)
     {
      if(ticket == 0)
         return;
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

   void EscribirDiario(void)
     {
      if(m_abierto)
        {
         //--- Replica Fin()+Archivar() del arnes de verificacion: la posicion
         //--- que quedo abierta al terminar la corrida se archiva con su
         //--- precio y su resultado, no solo con el aviso (M8).
         m_actual.aviso = TESIS_CIERRE_DIFERIDO;
         m_actual.barra_ejecucion_salida = m_ultima_barra;
         if(m_trade.ResultPrice() > 0.0)
            m_actual.precio_salida = m_trade.ResultPrice();
         SumarDeal(m_trade.ResultDeal(), m_actual.beneficio, m_actual.swap, m_actual.comision);
         ArrayResize(m_ops, m_n_ops + 1);
         m_ops[m_n_ops] = m_actual;
         m_n_ops++;
        }
      int f = FileOpen(m_csv, FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
      if(f == INVALID_HANDLE)
        {
         Print("TesisArnesVivo: no se pudo abrir ", m_csv, " error ", GetLastError());
         return;
        }
      FileWrite(f, "n", "direccion", "barra_ejecucion_entrada", "precio_entrada",
                "barra_ejecucion_salida", "precio_salida", "tamano", "lotes", "beneficio", "swap", "comision", "aviso");
      int digitos = (int)SymbolInfoInteger(m_simbolo, SYMBOL_DIGITS);
      for(int i = 0; i < m_n_ops; i++)
         FileWrite(f, IntegerToString(m_ops[i].n), "largo",
                   TimeToString(m_ops[i].barra_ejecucion_entrada, TIME_DATE | TIME_MINUTES),
                   DoubleToString(m_ops[i].precio_entrada, digitos),
                   TimeToString(m_ops[i].barra_ejecucion_salida, TIME_DATE | TIME_MINUTES),
                   DoubleToString(m_ops[i].precio_salida, digitos),
                   DoubleToString(m_ops[i].tamano, 8), DoubleToString(m_ops[i].lotes, 4),
                   DoubleToString(m_ops[i].beneficio, 2), DoubleToString(m_ops[i].swap, 2),
                   DoubleToString(m_ops[i].comision, 2), m_ops[i].aviso);
      FileClose(f);
     }

   //--- No repite el mismo texto en el log mas de una vez por minuto: un
   //--- aviso que se repite tick a tick (mercado cerrado, cierre rechazado)
   //--- ahoga el log sin agregar informacion nueva (M11). El panel (Comment)
   //--- siempre se actualiza, tenga o no cooldown el log.
   void Evento(const string texto)
     {
      m_evento = TimeToString(TimeCurrent(), TIME_DATE | TIME_MINUTES) + " " + texto;
      if(!QmEsTester())
        {
         datetime ahora = TimeCurrent();
         if(texto != m_evento_impreso || ahora - m_hora_impreso >= 60)
           {
            Print(QM_ID, ": ", texto);
            m_evento_impreso = texto;
            m_hora_impreso   = ahora;
           }
        }
      Panel();
     }

   void Panel(void)
     {
      if(QmEsTester())
         return;
      double resultado = QmResultadoDesde(m_magico, m_simbolo, "", m_capital.Desde());
      string t = "Quant Modeling - " + QM_ID + "\n";
      t += "Va en: " + QM_SIMBOLO_ESPERADO + " (" + QM_PERIODO_TEXTO + ")\n";
      string sin_permiso = QmSinPermiso();
      if(m_bloqueo != "")
         t += "NO OPERA: " + m_bloqueo + "\n";
      else if(sin_permiso != "")
         t += "NO OPERA: " + sin_permiso + "\n";
      else
         t += "Operando\n";
      if(m_aviso != "")
         t += "Aviso: " + m_aviso + "\n";
      if(m_sin_estado)
         t += "ATENCION: posicion retomada sin el estado de la estrategia: su salida puede no llegar; "
              "revisala o cerrala a mano\n";
      t += StringFormat("Capital asignado: %.2f desde %s\n", m_capital.Capital(),
                        TimeToString(m_capital.Desde(), TIME_DATE | TIME_MINUTES));
      t += StringFormat("Resultado desde entonces: %.2f - equity propia: %.2f\n", resultado,
                        m_capital.Capital() + resultado);
      t += m_abierto ? StringFormat("Posicion: %.2f lotes a %s\n", m_lotes, DoubleToString(m_precio_entrada, _Digits))
                     : "Sin posicion\n";
      if(m_ultimo_lote > 0.0)
         t += StringFormat("Ultimo lote: %.2f\n", m_ultimo_lote);
      if(m_evento != "")
         t += "Ultimo evento: " + m_evento;
      Comment(t);
     }
  };
//+------------------------------------------------------------------+
