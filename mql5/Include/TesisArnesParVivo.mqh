//+------------------------------------------------------------------+
//| TesisArnesParVivo.mqh                                            |
//| El arnes de cuenta real de los ports de PAR.                     |
//|                                                                  |
//| MISMA CLASE Y MISMA API QUE TesisArnesPar.mqh                    |
//|   La pata A es el grafico; B se lee por marca de tiempo exacta   |
//|   (decisions/0098). La corta se abre primero con el 50% de la    |
//|   equity y la larga despues con el 75% (decisions/0105). Si la   |
//|   larga no abre, se cierra la corta: las dos patas o ninguna.    |
//|   NO "ARREGLAR" NADA DE ESTO.                                    |
//|                                                                  |
//| LO NUEVO ES SOLO LA EJECUCION (decisions/0167), como en          |
//| TesisArnesVivo.mqh, y el chequeo de que el grafico sea la pata A.|
//|   Cada pata se identifica por magico + simbolo + TIPO: largo el  |
//|   spread = A BUY y B SELL; corto, A SELL y B BUY. Un ticket 0    |
//|   nunca quiere decir "cerrada": se busca.                        |
//|                                                                  |
//| EL ESTADO SE GUARDA RECIEN TERMINADA LA BARRA                    |
//|   Igual que TesisArnesVivo.mqh: BarraNueva() marca "sucio" y el  |
//|   estado del port se guarda al empezar la proxima llamada o en   |
//|   Fin(), cuando el port ya actualizo sus variables. Y se LEE en  |
//|   el primer BarraNueva(), no en Inicio(): el port puede seguir   |
//|   inicializando variables en OnInit despues de Inicio().         |
//|                                                                  |
//| EN EL TESTER escribe <QM_ID>_vivo.csv en Common Files con el     |
//| formato del arnes de verificacion de pares (una fila por pata),  |
//| para la prueba de fidelidad.                                     |
//+------------------------------------------------------------------+
#property strict

#include <TesisVivoComun.mqh>

#define TESIS_SIN_AVISO       ""
#define TESIS_PATA_HUERFANA   "la segunda pata no abrio: apertura abortada"
#define TESIS_CIERRE_DIFERIDO "el cierre fue rechazado y se reintento en barras posteriores"

//--- Fracciones de la equity. NO son iguales (decisions/0105).
#define TESIS_FRACCION_CORTA  0.50
#define TESIS_FRACCION_LARGA  0.75

struct TesisPata
  {
   string   simbolo;
   string   direccion;       // "largo" | "corto"
   double   precio_entrada;
   double   precio_salida;
   double   tamano;
   double   lotes;
   double   beneficio;
   double   swap;
   double   comision;
   string   aviso;
  };

struct TesisAperturaPar
  {
   int       n;
   datetime  barra_ejecucion_entrada;
   datetime  barra_ejecucion_salida;
   TesisPata pata_a;
   TesisPata pata_b;
   string    aviso;
  };

class CTesisArnesPar
  {
private:
   CTrade           m_trade;
   CQmCapital       m_capital;
   string           m_simbolo_a;
   string           m_simbolo_b;
   ulong            m_magico;
   bool             m_netting;
   string           m_archivo_estado;
   string           m_bloqueo;
   bool             m_bloqueo_patas;
   bool             m_timeframe_incorrecto;
   bool             m_esperar_primera;
   string           m_aviso;
   string           m_evento;
   string           m_evento_impreso;
   datetime         m_hora_impreso;
   datetime         m_ultima_barra;
   bool             m_estado_sucio;
   bool             m_abierto;
   bool             m_largo;          // direccion del SPREAD, no de una pata
   ulong            m_ticket_a;
   ulong            m_ticket_b;
   double           m_lotes_a;
   double           m_lotes_b;
   double           m_precio_a;
   double           m_precio_b;
   bool             m_cerrada_a;
   bool             m_cerrada_b;
   double           m_ultimo_lote_a;
   double           m_ultimo_lote_b;
   uint             m_ultimo_mantenimiento;
   bool             m_entrada_pendiente;
   bool             m_pendiente_largo;
   datetime         m_barra_entrada;
   uint             m_ultimo_reintento_entrada;
   bool             m_salida_pendiente;
   uint             m_ultimo_reintento_salida;
   bool             m_restaurar;
   bool             m_sin_estado;
   string           m_csv;
   TesisAperturaPar m_ops[];
   int              m_n_ops;
   TesisAperturaPar m_actual;
#ifdef QM_PROBAR_ESTADO
   int              m_procesadas;
   int              m_proxima_prueba;
   int              m_pruebas;
   string           m_prueba_falla;
#endif

public:
                    CTesisArnesPar(void): m_bloqueo_patas(false), m_timeframe_incorrecto(false),
                                          m_esperar_primera(false), m_hora_impreso(0), m_ultima_barra(0),
                                          m_estado_sucio(false), m_abierto(false), m_largo(false),
                                          m_ticket_a(0), m_ticket_b(0), m_lotes_a(0.0), m_lotes_b(0.0),
                                          m_precio_a(0.0), m_precio_b(0.0), m_cerrada_a(false),
                                          m_cerrada_b(false), m_ultimo_lote_a(0.0), m_ultimo_lote_b(0.0),
                                          m_ultimo_mantenimiento(0), m_entrada_pendiente(false),
                                          m_pendiente_largo(false), m_barra_entrada(0),
                                          m_ultimo_reintento_entrada(0), m_salida_pendiente(false),
                                          m_ultimo_reintento_salida(0), m_restaurar(false), m_sin_estado(false),
                                          m_n_ops(0) {}

   //--- Misma firma que el de verificacion. `desde`, `hasta` y `csv` no se
   //--- usan: en vivo no hay ventana de fechas ni CSV.
   void Inicio(const string simbolo_a, const string simbolo_b, const datetime desde,
               const datetime hasta, const string csv)
     {
      m_simbolo_a = simbolo_a;
      m_simbolo_b = simbolo_b;
      m_magico    = QmMagico();
      m_netting   = (AccountInfoInteger(ACCOUNT_MARGIN_MODE) != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING);
      m_csv       = QM_ID + "_vivo.csv";
      m_trade.SetExpertMagicNumber(m_magico);
      m_trade.SetTypeFillingBySymbol(simbolo_a);
      m_trade.SetDeviationInPoints(InpDesvio);
      m_trade.LogLevel(LOG_LEVEL_ERRORS);
      m_timeframe_incorrecto = (_Period != QM_PERIODO);
      //--- Los bloqueos de las patas (segunda pata inexistente, la misma dos
      //--- veces, el grafico de B) se suman a los iniciales: los dos se ven.
      string patas    = BloqueoDePatas();
      m_bloqueo_patas = (patas != "");
      m_bloqueo       = QmBloqueoInicial();
      if(patas != "")
         m_bloqueo = (m_bloqueo == "") ? patas : (m_bloqueo + " | " + patas);
      m_aviso = QmAvisoSimbolo(simbolo_a, QM_SIMBOLO_ESPERADO);
      string aviso_b = AvisoSimboloB();
      if(aviso_b != "")
         m_aviso = (m_aviso == "") ? aviso_b : (m_aviso + " | " + aviso_b);
      if(m_netting)
        {
         string av = "cuenta de compensacion (netting): no pongas otro EA en " + simbolo_a + " ni en " + simbolo_b;
         m_aviso = (m_aviso == "") ? av : (m_aviso + " | " + av);
        }
      m_capital.Fijar(QmArchivo("capital", m_magico), InpCapital);
      if(InpCapital > 0.0)
         Evento(m_capital.Nueva() ? StringFormat("capital asignado %.2f desde ahora", InpCapital)
                                  : StringFormat("capital asignado %.2f desde %s", InpCapital,
                                                 TimeToString(m_capital.Desde(), TIME_DATE | TIME_MINUTES)));
      //--- Con el grafico o las patas mal puestos no se retoma nada: en el
      //--- grafico de B, "la pata A" seria B y una sola pata encontrada se
      //--- cerraria, dejando huerfana la otra del spread real.
      if(m_bloqueo_patas)
         Evento("no retoma posiciones: " + patas);
      else
         Retomar();
      m_archivo_estado = QmArchivo("estado", m_magico);
#ifdef QM_PROBAR_ESTADO
      m_procesadas     = 0;
      m_proxima_prueba = QM_PROBAR_ESTADO;
      m_pruebas        = 0;
      m_prueba_falla   = "";
#endif
      //--- En el tester m_ultima_barra arranca en 0 y NO activa la espera de
      //--- la primera barra: el arnes de verificacion procesa esa primera
      //--- barra ya en el primer tick (TesisArnesPar.mqh).
      if(QmEsTester())
         m_ultima_barra = 0;
      else
        {
         //--- Como si no hubiera estado: espera la apertura de la proxima
         //--- barra. El estado guardado NO se lee aca (F1): el port puede
         //--- seguir inicializando sus variables en OnInit despues de Inicio
         //--- y borraria lo restaurado. Se lee al empezar el primer
         //--- BarraNueva (Restaurar).
         datetime actual = (datetime)SeriesInfoInteger(simbolo_a, _Period, SERIES_LASTBAR_DATE);
         m_ultima_barra = actual;
         if(actual == 0)
            m_esperar_primera = true;
         m_restaurar = true;
        }
      Panel();
     }

   ulong MagicoDelNombre(void) { return(QmMagico()); }

   //--- Verdadero una sola vez por barra de A, en su apertura. Los demas
   //--- ticks reintentan lo pendiente: el port llama a esto en cada tick.
   bool BarraNueva(void)
     {
      //--- Lo primero de todo, una sola vez: el estado guardado, ya con
      //--- OnInit del port terminado (F1). Nunca en el tester.
      if(m_restaurar)
         Restaurar();
      //--- Con el timeframe equivocado el port no procesa nada. Lo que no usa
      //--- indices de barra (ver si una pata desaparecio y reintentar un
      //--- cierre pendiente) sigue corriendo, para poder cerrar una pata sola.
      if(m_timeframe_incorrecto)
        {
         if(QmPuedeReintentar(m_ultimo_mantenimiento))
            Sincronizar();
         if(m_salida_pendiente && QmPuedeReintentar(m_ultimo_reintento_salida))
            ReintentarCierre();
         return(false);
        }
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
         datetime primera = (datetime)SeriesInfoInteger(m_simbolo_a, _Period, SERIES_LASTBAR_DATE);
         if(primera == 0)
            return(false);
         m_ultima_barra    = primera;
         m_esperar_primera = false;
         return(false);
        }
      datetime actual = (datetime)SeriesInfoInteger(m_simbolo_a, _Period, SERIES_LASTBAR_DATE);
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
      //--- Una pata cerrada fuera del EA (a mano, stop out) no puede esperar
      //--- a la barra siguiente para que se cierre la otra (F4): se mira en
      //--- cada tick, como mucho cada 5 segundos. En el tester no hace nada.
      else if(QmPuedeReintentar(m_ultimo_mantenimiento))
         Sincronizar();
      //--- El reintento de salida va DESPUES de la transicion de barra, como
      //--- en el de verificacion: un cierre que se arrastra a la barra nueva
      //--- se archiva con esa barra.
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

   bool     EnVentana(void)           { return(true); }
   bool     Abierto(void) const       { return(m_abierto); }
   bool     SpreadLargo(void) const   { return(m_largo); }
   datetime HoraDeLaBarra(void) const { return(m_ultima_barra); }

   //--- La barra de B se busca por marca de tiempo EXACTA (decisions/0098).
   bool CierreDeB(const datetime hora, double &salida)
     {
      int s = iBarShift(m_simbolo_b, _Period, hora, true);
      if(s < 0)
         return(false);
      salida = iClose(m_simbolo_b, _Period, s);
      return(salida > 0.0);
     }

   double CierreDeA(const int desplazamiento) { return(iClose(m_simbolo_a, _Period, desplazamiento)); }

   //--- Largo el spread = comprar A y vender B. Un giro primero cierra y no
   //--- abre, como el arnes de verificacion (decisions/0048).
   bool AbrirSpread(const bool largo)
     {
      if(m_abierto && largo != m_largo)
        {
         Cerrar();
         return(false);
        }
      if(m_abierto || m_salida_pendiente)
         return(false);
      if(m_bloqueo != "")
        {
         Evento("no abre: " + m_bloqueo);
         return(false);
        }
      string permiso = QmSinPermiso();
      if(permiso != "")
        {
         Evento("no abre: " + permiso);
         return(false);
        }
      m_pendiente_largo = largo;
      m_barra_entrada   = m_ultima_barra;
      return(IntentarEntrada());
     }

   bool Cerrar(void)
     {
      if(!m_abierto)
         return(false);
      if(CerrarPatas())
        {
         Archivar("cerro el spread");
         return(true);
        }
      m_salida_pendiente = true;
      m_estado_sucio     = true;
      if(QmEsTester())
         m_actual.aviso = TESIS_CIERRE_DIFERIDO;
      Evento("el cierre no se ejecuto entero: se reintenta en cada tick hasta cerrar las dos patas");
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
      //--- Sin ningun tick desde Inicio, el estado guardado no se leyo
      //--- todavia: guardar ahora lo pisaria con las variables recien
      //--- inicializadas del port. El archivo queda como estaba.
      if(!m_timeframe_incorrecto && !m_restaurar)
         QmGuardarEstado(m_archivo_estado, m_ultima_barra, m_salida_pendiente);
      Comment("");
     }

private:
   //--- El estado guardado, al empezar el primer BarraNueva (F1); igual que
   //--- cuando se leia en Inicio. Sin estado valido y con un spread retomado
   //--- entero, si el port guarda variables, el panel avisa mientras ese
   //--- spread siga abierto (F6). Una pata sola retomada ya se esta cerrando.
   void Restaurar(void)
     {
      m_restaurar = false;
      bool salida_guardada = false;
      datetime guardada = QmLeerEstado(m_archivo_estado, salida_guardada);
      if(guardada > 0)
        {
         datetime actual = (datetime)SeriesInfoInteger(m_simbolo_a, _Period, SERIES_LASTBAR_DATE);
         m_ultima_barra    = guardada;
         m_esperar_primera = false;
         int faltan = (actual > guardada) ? Bars(m_simbolo_a, _Period, guardada, actual) - 2 : 0;
         Evento(faltan > 0 ? StringFormat("retomo el estado de la estrategia; estuvo apagado %d barras, que no se procesaron", faltan)
                           : "retomo el estado de la estrategia");
         if(salida_guardada && m_abierto)
            m_salida_pendiente = true;   // habia un cierre reintentandose y queda alguna pata propia
         return;
        }
      if(m_abierto && !m_salida_pendiente && StringLen(QM_FIRMA_ESTADO) > 0)
        {
         m_sin_estado = true;
         Evento("spread retomado sin el estado de la estrategia");
        }
     }

   ENUM_POSITION_TYPE TipoA(const bool largo) const { return(largo ? POSITION_TYPE_BUY : POSITION_TYPE_SELL); }
   ENUM_POSITION_TYPE TipoB(const bool largo) const { return(largo ? POSITION_TYPE_SELL : POSITION_TYPE_BUY); }

   string BloqueoDePatas(void)
     {
      if(m_simbolo_a == m_simbolo_b)
         return("las dos patas son el mismo simbolo: revisa InpSimboloB");
      if(!SymbolSelect(m_simbolo_b, true))
         return("la segunda pata " + m_simbolo_b + " no existe en este broker: carga su nombre en InpSimboloB");
      if(QM_SIMBOLO_B_ESPERADO != "" && QmAvisoSimbolo(m_simbolo_a, QM_SIMBOLO_B_ESPERADO) == ""
         && QmAvisoSimbolo(m_simbolo_a, QM_SIMBOLO_ESPERADO) != "")
         return("este grafico es la segunda pata (" + QM_SIMBOLO_B_ESPERADO + "): el EA va en el grafico de "
                + QM_SIMBOLO_ESPERADO + ", si no invierte la estrategia");
      return("");
     }

   //--- Lo mismo que QmAvisoSimbolo, dicho para la segunda pata.
   string AvisoSimboloB(void)
     {
      if(QmAvisoSimbolo(m_simbolo_b, QM_SIMBOLO_B_ESPERADO) == "")
         return("");
      return("la segunda pata es " + m_simbolo_b + " y esta estrategia usa " + QM_SIMBOLO_B_ESPERADO
             + " (nombre de IC Markets): revisa InpSimboloB");
     }

   //--- El ticket, el volumen y el precio de la pata que acaba de abrir, de
   //--- la posicion real (C1): en cobertura ResultOrder() YA es el ticket de
   //--- la posicion; si no se puede seleccionar, o en compensacion, se busca
   //--- por magico + simbolo + tipo.
   ulong IdentificarPata(const string simbolo, const ENUM_POSITION_TYPE tipo, double &volumen, double &precio)
     {
      volumen = 0.0; precio = 0.0;
      if(!m_netting)
        {
         ulong t = m_trade.ResultOrder();
         if(t != 0 && PositionSelectByTicket(t) && PositionGetString(POSITION_SYMBOL) == simbolo)
           {
            volumen = PositionGetDouble(POSITION_VOLUME);
            precio  = PositionGetDouble(POSITION_PRICE_OPEN);
            return(t);
           }
        }
      datetime h;
      ulong t2 = QmPosicionPropiaTipo(m_magico, simbolo, m_netting, tipo, volumen, precio, h);
      if(t2 == 0)
        {
         //--- No deberia pasar: la orden se confirmo pero no se encuentra la
         //--- posicion. Ticket 0: el cierre la buscara de nuevo.
         volumen = m_trade.ResultVolume();
         precio  = m_trade.ResultPrice();
        }
      return(t2);
     }

   bool IntentarEntrada(void)
     {
      bool largo = m_pendiente_largo;
      ENUM_POSITION_TYPE tipo_a = TipoA(largo), tipo_b = TipoB(largo);
      //--- Antes de mandar nada se miran las patas propias de LOS DOS tipos en
      //--- A y en B: una orden de un intento anterior pudo llenarse tarde
      //--- (timeout, corte). Solo el par completo del sentido pedido, sin nada
      //--- mas, se adopta (I5). Cualquier otra cosa se cierra por el camino
      //--- normal de salida y en este intento no se abre.
      double va = 0.0, pa = 0.0, vb = 0.0, pb = 0.0, vac = 0.0, pac = 0.0, vbc = 0.0, pbc = 0.0;
      datetime h = 0;
      ulong ta  = QmPosicionPropiaTipo(m_magico, m_simbolo_a, m_netting, tipo_a, va, pa, h);
      ulong tb  = QmPosicionPropiaTipo(m_magico, m_simbolo_b, m_netting, tipo_b, vb, pb, h);
      ulong tac = QmPosicionPropiaTipo(m_magico, m_simbolo_a, m_netting, TipoA(!largo), vac, pac, h);
      ulong tbc = QmPosicionPropiaTipo(m_magico, m_simbolo_b, m_netting, TipoB(!largo), vbc, pbc, h);
      if(ta != 0 || tb != 0 || tac != 0 || tbc != 0)
        {
         m_entrada_pendiente = false;
         if(ta != 0 && tb != 0 && tac == 0 && tbc == 0)
           {
            TomarGrupo(largo, ta, va, pa, tb, vb, pb);
            Evento(StringFormat("ya tenia el spread %s abierto: adopta %.2f lotes en %s y %.2f en %s",
                                largo ? "largo" : "corto", va, m_simbolo_a, vb, m_simbolo_b));
            return(true);
           }
         if(tac != 0 || tbc != 0)
           {
            TomarGrupo(!largo, tac, vac, pac, tbc, vbc, pbc);
            Evento("habia patas propias del spread contrario: las cierra y no abre en este intento");
           }
         else
           {
            TomarGrupo(largo, ta, va, pa, tb, vb, pb);
            Evento("ya tenia una sola pata abierta (" + (ta != 0 ? m_simbolo_a : m_simbolo_b)
                   + "): la cierra, las dos patas o ninguna, y no abre en este intento");
           }
         Cerrar();
         //--- Si cerro el grupo contrario y quedo plano, lo que sobra del sentido
         //--- pedido (una pata sola o un par junto a la suelta contraria) se
         //--- cierra en este mismo intento, sin esperar al barrido.
         if(!m_abierto && !m_salida_pendiente && TomarPropias() != 0)
           {
            Evento("quedaban patas propias del sentido pedido: las cierra y no abre en este intento");
            Cerrar();
           }
         return(false);
        }
      //--- El modo del simbolo se revisa en CADA intento, en las dos patas: el
      //--- broker puede pasar uno a solo-cierre en cualquier momento.
      string cerrado_a = QmSimboloCerrado(m_simbolo_a);
      string cerrado_b = QmSimboloCerrado(m_simbolo_b);
      if(cerrado_a != "" || cerrado_b != "")
        {
         m_entrada_pendiente = false;
         Evento("no abre: " + (cerrado_a != "" ? cerrado_a + " (" + m_simbolo_a + ")"
                                                : cerrado_b + " (" + m_simbolo_b + ")"));
         return(false);
        }
      if(!QmMercadoAbierto(m_simbolo_a) || !QmMercadoAbierto(m_simbolo_b))
        {
         m_entrada_pendiente = true;
         Evento("mercado cerrado en una pata: la entrada espera dentro de esta barra");
         return(false);
        }
      string sim_corto = largo ? m_simbolo_b : m_simbolo_a;
      string sim_largo = largo ? m_simbolo_a : m_simbolo_b;
      //--- Una sola lectura de equity para las dos patas, como el de
      //--- verificacion: la equity propia no cambia al abrir.
      double equity = m_capital.Capital() + QmResultadoDesde(m_magico, m_simbolo_a, m_simbolo_b, m_capital.Desde());
      string motivo = "", motivo_largo = "";
      double bid_corto = SymbolInfoDouble(sim_corto, SYMBOL_BID);
      double ask_largo = SymbolInfoDouble(sim_largo, SYMBOL_ASK);
      double l_corto = QmLote(sim_corto, bid_corto, equity * TESIS_FRACCION_CORTA, false, motivo);
      if(l_corto <= 0.0)
        {
         m_entrada_pendiente = false;
         Evento("no abre: " + motivo);
         return(false);
        }
      double l_largo = QmLote(sim_largo, ask_largo, equity * TESIS_FRACCION_LARGA, true, motivo_largo);
      if(l_largo <= 0.0)
        {
         m_entrada_pendiente = false;
         Evento("no abre: " + motivo_largo);
         return(false);
        }
      //--- Abre igual, pero con algun lote recortado al maximo del simbolo.
      if(motivo != "")
         Evento(motivo);
      if(motivo_largo != "")
         Evento(motivo_largo);
      //--- QmLote mira el margen de cada pata sola; las dos juntas tienen que
      //--- entrar, si no la larga fallaria con la corta ya abierta.
      double margen_c = 0.0, margen_l = 0.0;
      if(OrderCalcMargin(ORDER_TYPE_SELL, sim_corto, l_corto, bid_corto, margen_c)
         && OrderCalcMargin(ORDER_TYPE_BUY, sim_largo, l_largo, ask_largo, margen_l)
         && margen_c + margen_l > AccountInfoDouble(ACCOUNT_MARGIN_FREE))
        {
         m_entrada_pendiente = false;
         Evento(StringFormat("no abre: margen libre insuficiente para las dos patas (%.2f lotes de %s y %.2f de %s)",
                             l_corto, sim_corto, l_largo, sim_largo));
         return(false);
        }
      TesisPata corta, larga;
      ArmarPata(corta, sim_corto, "corto");
      ArmarPata(larga, sim_largo, "largo");

      //--- Primero la corta. Si no abre, no se toco nada.
      uint rc = 0;
      if(!QmEnviar(m_trade, false, sim_corto, l_corto, m_magico, m_netting, rc))
        {
         m_entrada_pendiente = QmEntradaEspera(rc);
         Evento("la pata corta no abrio (codigo " + QmRc(rc) + ")"
                + (m_entrada_pendiente ? ": se reintenta dentro de esta barra" : ""));
         return(false);
        }
      double v_corto = 0.0, p_corto = 0.0;
      ulong t_corto = IdentificarPata(sim_corto, POSITION_TYPE_SELL, v_corto, p_corto);
      LlenarApertura(corta);

      if(!QmEnviar(m_trade, true, sim_largo, l_largo, m_magico, m_netting, rc))
        {
         //--- La corta quedo desnuda: se cierra en el acto. Se registra como
         //--- abierta con una sola pata y se cierra con el mismo camino que
         //--- cualquier salida; si el cierre no sale, queda pendiente y se
         //--- reintenta en cada tick.
         m_entrada_pendiente = false;
         if(largo) FijarPatas(0, 0.0, 0.0, t_corto, v_corto, p_corto);
         else      FijarPatas(t_corto, v_corto, p_corto, 0, 0.0, 0.0);
         m_abierto      = true;
         m_largo        = largo;
         m_estado_sucio = true;
         if(QmEsTester())
           {
            corta.aviso = TESIS_PATA_HUERFANA;
            larga.aviso = TESIS_PATA_HUERFANA;
            m_actual.n                       = m_n_ops;
            m_actual.barra_ejecucion_entrada = m_ultima_barra;
            AsignarPatas(m_actual, largo, corta, larga);
            m_actual.aviso                   = TESIS_PATA_HUERFANA;
           }
         string que = "la pata larga no abrio (codigo " + QmRc(rc) + ")";
         if(CerrarPatas())
           {
            Archivar(que + ": se cerro la corta, las dos patas o ninguna");
            return(false);
           }
         m_salida_pendiente = true;
         Evento("ATENCION: " + que + " y la corta no se pudo cerrar todavia; se reintenta en cada tick");
         return(false);
        }
      double v_largo = 0.0, p_largo = 0.0;
      ulong t_largo = IdentificarPata(sim_largo, POSITION_TYPE_BUY, v_largo, p_largo);
      LlenarApertura(larga);

      if(largo) FijarPatas(t_largo, v_largo, p_largo, t_corto, v_corto, p_corto);
      else      FijarPatas(t_corto, v_corto, p_corto, t_largo, v_largo, p_largo);
      m_entrada_pendiente = false;
      m_abierto           = true;
      m_largo             = largo;
      m_estado_sucio      = true;
      if(QmEsTester())
        {
         m_actual.n                       = m_n_ops;
         m_actual.barra_ejecucion_entrada = m_ultima_barra;
         AsignarPatas(m_actual, largo, corta, larga);
         m_actual.aviso                   = TESIS_SIN_AVISO;
        }
      Evento(StringFormat("abrio el spread %s: %.2f lotes corto en %s y %.2f largo en %s",
                          largo ? "largo" : "corto", v_corto, sim_corto, v_largo, sim_largo));
      return(true);
     }

   //--- Las patas se guardan por SIMBOLO (A y B), no por direccion.
   void FijarPatas(const ulong t_a, const double v_a, const double p_a,
                   const ulong t_b, const double v_b, const double p_b)
     {
      m_ticket_a = t_a; m_lotes_a = v_a; m_precio_a = p_a; m_cerrada_a = false;
      m_ticket_b = t_b; m_lotes_b = v_b; m_precio_b = p_b; m_cerrada_b = false;
      if(v_a > 0.0) m_ultimo_lote_a = v_a;
      if(v_b > 0.0) m_ultimo_lote_b = v_b;
     }

   void Plano(void)
     {
      m_abierto          = false;
      m_salida_pendiente = false;
      m_ticket_a = 0; m_ticket_b = 0; m_lotes_a = 0.0; m_lotes_b = 0.0;
      m_precio_a = 0.0; m_precio_b = 0.0;
      m_cerrada_a = false; m_cerrada_b = false;
      m_estado_sucio = true;
      m_sin_estado   = false;
     }

   //--- Cierra una pata con la orden opuesta. Ticket 0 no es "cerrada": se
   //--- busca por magico + simbolo + tipo. Una pata que ya cerro en un
   //--- intento anterior (`cerrada`) no se vuelve a tocar: en compensacion,
   //--- buscarla de nuevo podria encontrar el volumen de otro EA.
   bool CerrarPata(ulong &ticket, double &lotes, bool &cerrada, const string simbolo, const bool era_compra,
                   TesisPata &registro)
     {
      if(cerrada)
         return(true);
      ENUM_POSITION_TYPE tipo = era_compra ? POSITION_TYPE_BUY : POSITION_TYPE_SELL;
      double v = 0.0, p = 0.0; datetime h = 0;
      if(!m_netting && ticket == 0)
         ticket = QmPosicionPropiaTipo(m_magico, simbolo, m_netting, tipo, v, p, h);
      if(!QmPosicionExisteTipo(m_netting, ticket, simbolo, m_magico, tipo))
        {
         cerrada = true;               // no estaba (o nunca abrio): se da por cerrada
         return(true);
        }
      if(!QmMercadoAbierto(simbolo))
         return(false);
      //--- Lotes propios desconocidos (la pata que la orden dio por fallida
      //--- pero se lleno igual): se cierra la posicion propia entera.
      double a_cerrar = lotes;
      if(a_cerrar <= 0.0)
        {
         QmPosicionPropiaTipo(m_magico, simbolo, m_netting, tipo, v, p, h);
         a_cerrar = v;
        }
      ulong deal_antes = m_trade.ResultDeal();
      uint rc = 0;
      string nota = "";
      m_trade.SetTypeFillingBySymbol(simbolo);
      if(!QmCerrar(m_trade, m_netting, ticket, m_magico, simbolo, era_compra, a_cerrar, rc, nota))
        {
         //--- Un cierre parcial tampoco cierra la pata: queda pendiente con el
         //--- remanente y se reintenta (F3).
         Evento(nota != "" ? nota : "el cierre de " + simbolo + " fue rechazado (codigo " + QmRc(rc) + ")");
         return(false);
        }
      //--- Solo si hubo una ejecucion nueva: QmCerrar tambien da por hecha una
      //--- salida que ya no tenia posicion, sin mandar orden.
      if(m_trade.ResultDeal() != 0 && m_trade.ResultDeal() != deal_antes)
         LlenarSalida(registro);
      cerrada = true;
      return(true);
     }

   bool CerrarPatas(void)
     {
      bool ok_a = CerrarPata(m_ticket_a, m_lotes_a, m_cerrada_a, m_simbolo_a, m_largo, m_actual.pata_a);
      bool ok_b = CerrarPata(m_ticket_b, m_lotes_b, m_cerrada_b, m_simbolo_b, !m_largo, m_actual.pata_b);
      return(ok_a && ok_b);
     }

   void ReintentarCierre(void)
     {
      if(!m_abierto)
        {
         m_salida_pendiente = false;
         m_estado_sucio     = true;
         return;
        }
      if(CerrarPatas())
         Archivar("cerro el spread");
     }

   //--- Si una pata desaparecio (cerrada a mano o por stop out), se cierra la
   //--- otra: las dos patas o ninguna. Si no queda ninguna, el arnes queda
   //--- plano.
   void Sincronizar(void)
     {
      if(QmEsTester() || !m_abierto || m_salida_pendiente)
         return;
      bool a = QmPosicionExisteTipo(m_netting, m_ticket_a, m_simbolo_a, m_magico, TipoA(m_largo));
      bool b = QmPosicionExisteTipo(m_netting, m_ticket_b, m_simbolo_b, m_magico, TipoB(m_largo));
      if(a && b)
         return;
      if(!a && !b)
        {
         Plano();
         Evento("las dos patas ya no estaban abiertas (cerradas fuera del EA): queda sin posicion");
         return;
        }
      Evento("una pata se cerro fuera del EA: cierra la otra, las dos patas o ninguna");
      Cerrar();
     }

   //--- Pone un grupo de patas propias (un par o una sola) como el spread
   //--- en curso, para adoptarlo o cerrarlo por el camino normal de salida.
   void TomarGrupo(const bool largo, const ulong ta, const double va, const double pa,
                   const ulong tb, const double vb, const double pb)
     {
      FijarPatas(ta, va, pa, tb, vb, pb);
      m_abierto      = true;
      m_largo        = largo;
      m_estado_sucio = true;
      if(QmEsTester())
        {
         TesisPata pata_a, pata_b;
         ArmarPata(pata_a, m_simbolo_a, largo ? "largo" : "corto");
         ArmarPata(pata_b, m_simbolo_b, largo ? "corto" : "largo");
         PataDesdePosicion(pata_a, va, pa);
         PataDesdePosicion(pata_b, vb, pb);
         m_actual.n                       = m_n_ops;
         m_actual.barra_ejecucion_entrada = m_ultima_barra;
         m_actual.pata_a                  = pata_a;
         m_actual.pata_b                  = pata_b;
         m_actual.aviso                   = (ta != 0 && tb != 0) ? TESIS_SIN_AVISO : TESIS_PATA_HUERFANA;
        }
     }

   //--- Busca las patas propias y toma un grupo. La direccion sale de la pata
   //--- A (BUY = spread largo) o, si solo esta B, de B (SELL = largo).
   //--- Devuelve 0 si no hay nada, 1 si tomo un par completo y 2 si tomo una
   //--- sola pata (que hay que cerrar). Lo que quede en sentido contrario
   //--- (solo posible en cobertura) no se toca aca: se avisa, y la proxima
   //--- barra sin posicion lo vuelve a barrer.
   int TomarPropias(void)
     {
      double va = 0.0, pa = 0.0, vb = 0.0, pb = 0.0; datetime ha = 0, hb = 0;
      bool largo = true;
      ulong ta = QmPosicionPropiaTipo(m_magico, m_simbolo_a, m_netting, POSITION_TYPE_BUY, va, pa, ha);
      if(ta == 0)
        {
         ta = QmPosicionPropiaTipo(m_magico, m_simbolo_a, m_netting, POSITION_TYPE_SELL, va, pa, ha);
         if(ta != 0)
            largo = false;
        }
      ulong tb = 0;
      if(ta != 0)
         tb = QmPosicionPropiaTipo(m_magico, m_simbolo_b, m_netting, TipoB(largo), vb, pb, hb);
      else
        {
         tb = QmPosicionPropiaTipo(m_magico, m_simbolo_b, m_netting, POSITION_TYPE_SELL, vb, pb, hb);
         if(tb == 0)
           {
            tb = QmPosicionPropiaTipo(m_magico, m_simbolo_b, m_netting, POSITION_TYPE_BUY, vb, pb, hb);
            if(tb != 0)
               largo = false;
           }
        }
      if(ta == 0 && tb == 0)
         return(0);
      TomarGrupo(largo, ta, va, pa, tb, vb, pb);
      double v, p; datetime h;
      if(QmPosicionPropiaTipo(m_magico, m_simbolo_a, m_netting, TipoA(!largo), v, p, h) != 0
         || QmPosicionPropiaTipo(m_magico, m_simbolo_b, m_netting, TipoB(!largo), v, p, h) != 0)
         Evento("ATENCION: hay posiciones propias en sentido contrario a este spread: se cierran en las proximas barras sin posicion");
      if(ta != 0 && tb != 0)
         return(1);
      return(2);
     }

   //--- Despues de un reinicio. Una sola pata se cierra en el primer tick
   //--- (salida pendiente): no se manda ninguna orden desde OnInit.
   void Retomar(void)
     {
      int r = TomarPropias();
      if(r == 1)
         Evento(StringFormat("retomo su spread %s abierto: %.2f lotes en %s y %.2f en %s",
                             m_largo ? "largo" : "corto", m_lotes_a, m_simbolo_a, m_lotes_b, m_simbolo_b));
      else if(r == 2)
        {
         m_salida_pendiente = true;
         Evento("encontro una sola pata abierta (" + (m_ticket_a != 0 ? m_simbolo_a : m_simbolo_b)
                + "): la cierra, las dos patas o ninguna");
        }
     }

   //--- En cada barra nueva SIN posicion (solo en vivo y con las patas bien
   //--- puestas): una orden que se lleno tarde (timeout, corte, un llenado
   //--- parcial que dejo un resto) no queda desnuda. Un par completo se
   //--- adopta; una pata sola se cierra por el camino normal de salida.
   void Barrer(void)
     {
      if(QmEsTester() || m_bloqueo_patas || m_abierto || m_salida_pendiente)
         return;
      int r = TomarPropias();
      if(r == 1)
         Evento(StringFormat("encontro su spread %s abierto estando sin posicion (una orden que se lleno tarde): "
                             "lo adopta, %.2f lotes en %s y %.2f en %s",
                             m_largo ? "largo" : "corto", m_lotes_a, m_simbolo_a, m_lotes_b, m_simbolo_b));
      else if(r == 2)
        {
         Evento("encontro una pata propia sola estando sin posicion (" + (m_ticket_a != 0 ? m_simbolo_a : m_simbolo_b)
                + "): la cierra, las dos patas o ninguna");
         Cerrar();
        }
     }

   void ArmarPata(TesisPata &p, const string simbolo, const string direccion)
     {
      p.simbolo = simbolo; p.direccion = direccion; p.precio_entrada = 0.0; p.precio_salida = 0.0;
      p.tamano = 0.0; p.lotes = 0.0; p.beneficio = 0.0; p.swap = 0.0; p.comision = 0.0; p.aviso = TESIS_SIN_AVISO;
     }

   void PataDesdePosicion(TesisPata &p, const double volumen, const double precio)
     {
      p.precio_entrada = precio;
      p.lotes          = volumen;
      p.tamano         = volumen * SymbolInfoDouble(p.simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
     }

   //--- El diario de fidelidad sigue con ResultPrice/ResultVolume directos,
   //--- como el arnes de verificacion.
   void LlenarApertura(TesisPata &p)
     {
      if(!QmEsTester())
         return;
      p.precio_entrada = m_trade.ResultPrice();
      p.lotes          = m_trade.ResultVolume();
      p.tamano         = p.lotes * SymbolInfoDouble(p.simbolo, SYMBOL_TRADE_CONTRACT_SIZE);
      SumarDeal(m_trade.ResultDeal(), p.beneficio, p.swap, p.comision);
     }

   void LlenarSalida(TesisPata &p)
     {
      if(!QmEsTester())
         return;
      p.precio_salida = m_trade.ResultPrice();
      SumarDeal(m_trade.ResultDeal(), p.beneficio, p.swap, p.comision);
     }

   //--- A y B por SIMBOLO, no por direccion.
   void AsignarPatas(TesisAperturaPar &op, const bool largo, const TesisPata &corta, const TesisPata &larga)
     {
      if(largo) { op.pata_a = larga; op.pata_b = corta; }
      else      { op.pata_a = corta; op.pata_b = larga; }
     }

   //--- Archiva la apertura en curso (en el tester) y deja el arnes plano.
   void Archivar(const string texto)
     {
      if(QmEsTester())
        {
         m_actual.barra_ejecucion_salida = m_ultima_barra;
         ArrayResize(m_ops, m_n_ops + 1);
         m_ops[m_n_ops] = m_actual;
         m_n_ops++;
        }
      Plano();
      Evento(texto);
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
      //--- Replica Fin() -> ArchivarPar() del arnes de verificacion: el
      //--- spread que quedo abierto se escribe con el aviso de cierre
      //--- diferido y la ultima barra como salida, con los precios de salida
      //--- de las patas que si llegaron a cerrar.
      if(m_abierto)
        {
         m_actual.aviso = TESIS_CIERRE_DIFERIDO;
         m_actual.barra_ejecucion_salida = m_ultima_barra;
         ArrayResize(m_ops, m_n_ops + 1);
         m_ops[m_n_ops] = m_actual;
         m_n_ops++;
        }
      int f = FileOpen(m_csv, FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
      if(f == INVALID_HANDLE)
        {
         Print("TesisArnesParVivo: no se pudo abrir ", m_csv, " error ", GetLastError());
         return;
        }
      FileWrite(f, "apertura", "simbolo", "direccion", "barra_ejecucion_entrada", "precio_entrada",
                "barra_ejecucion_salida", "precio_salida", "tamano", "lotes", "beneficio", "swap", "comision", "aviso");
      for(int i = 0; i < m_n_ops; i++)
        {
         EscribirPata(f, m_ops[i], m_ops[i].pata_a);
         EscribirPata(f, m_ops[i], m_ops[i].pata_b);
        }
      FileClose(f);
      Print("TesisArnesParVivo: ", m_n_ops, " aperturas (", m_n_ops * 2, " filas) escritas en ", m_csv);
     }

   void EscribirPata(const int f, const TesisAperturaPar &op, const TesisPata &p)
     {
      int digitos = (int)SymbolInfoInteger(p.simbolo, SYMBOL_DIGITS);
      string aviso = (p.aviso != TESIS_SIN_AVISO) ? p.aviso : op.aviso;
      FileWrite(f, IntegerToString(op.n), p.simbolo, p.direccion,
                TimeToString(op.barra_ejecucion_entrada, TIME_DATE | TIME_MINUTES),
                DoubleToString(p.precio_entrada, digitos),
                TimeToString(op.barra_ejecucion_salida, TIME_DATE | TIME_MINUTES),
                DoubleToString(p.precio_salida, digitos), DoubleToString(p.tamano, 8),
                DoubleToString(p.lotes, 4), DoubleToString(p.beneficio, 2), DoubleToString(p.swap, 2),
                DoubleToString(p.comision, 2), aviso);
     }

   //--- No repite el mismo texto en el log mas de una vez por minuto (M11).
   //--- El panel siempre se actualiza.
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
      double resultado = QmResultadoDesde(m_magico, m_simbolo_a, m_simbolo_b, m_capital.Desde());
      string t = "Quant Modeling - " + QM_ID + "\n";
      t += "Va en: " + QM_SIMBOLO_ESPERADO + " (" + QM_PERIODO_TEXTO + "). Segunda pata: " + m_simbolo_b + "\n";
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
      if(m_abierto)
         t += StringFormat("Spread %s abierto: %.2f lotes en %s a %s y %.2f en %s a %s%s\n",
                           m_largo ? "largo" : "corto",
                           m_lotes_a, m_simbolo_a, DoubleToString(m_precio_a, (int)SymbolInfoInteger(m_simbolo_a, SYMBOL_DIGITS)),
                           m_lotes_b, m_simbolo_b, DoubleToString(m_precio_b, (int)SymbolInfoInteger(m_simbolo_b, SYMBOL_DIGITS)),
                           m_salida_pendiente ? " (cerrando)" : "");
      else
         t += "Sin posicion\n";
      if(m_ultimo_lote_a > 0.0 || m_ultimo_lote_b > 0.0)
         t += StringFormat("Ultimo lote: %.2f en %s y %.2f en %s\n", m_ultimo_lote_a, m_simbolo_a,
                           m_ultimo_lote_b, m_simbolo_b);
      if(m_evento != "")
         t += "Ultimo evento: " + m_evento;
      Comment(t);
     }
  };
//+------------------------------------------------------------------+
