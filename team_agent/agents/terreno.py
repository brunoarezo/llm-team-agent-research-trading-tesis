"""El mapa de terreno: qué ya probó el equipo, y cómo le fue.

QUÉ RESUELVE
    La memoria normativa solo prohíbe. Nunca dice dónde SÍ mirar, así que el
    30 % de los ensayos del control fue a pares (1,3 % de aprobación) y 183 a
    30min (cero aprobadas), mientras tendencia, primas y ruptura a 4h aprobaban
    cerca del 9 %. Nadie en el equipo puede ver ese reparto: cada sesión ve
    quince vetos sueltos y cuarenta reglas, nunca el agregado.

POR QUÉ ESTO NO ROMPE LA FRONTERA DE decisions/0049
    Lo que cruza son RECUENTOS: cuántas ideas se enviaron en una celda, cuántas
    se aprobaron y en qué etapa murieron las demás. No cruza ninguna métrica
    medida sobre el tramo de evaluación —ni un Sharpe, ni un p-valor, ni un
    DSR— ni el nombre de ninguna estrategia aprobada. Es la misma clase de dato
    que 0056 ya autorizó para `portfolio_summary` (recuentos agregados),
    ampliada de "cuántas hay" a "dónde están" (decisions/0148).

    El texto lleva SOLO enteros y porcentajes enteros. Un decimal sería un
    canal por el que una métrica podría colarse sin que nadie lo notara, así
    que la regla se fija en los tests y no en la buena intención.

POR QUÉ SQL DIRECTO Y NO `analysis/panorama.py`
    `panorama.estrategias()` levanta la tabla entera con pandas y cruza cuatro
    joins para responder preguntas de análisis. Aquí hace falta lo contrario:
    una consulta agregada, barata, que se pueda correr al principio de cada
    sesión sobre la misma conexión que los hilos de la sesión comparten.

LA ETAPA DE MUERTE NO TIENE COLUMNA
    Se infiere, igual que en `panorama._etapa_de_caida`, pero con una regla
    expresable en SQL:

        aprobada      status IN ('ACTIVE', 'DORMANT')
        evaluación    hay fila en validation_reports
        optimizador   param_space no vacío  (el Coder llegó a declarar grilla)
        coder         el resto

    Se usa `param_space` y no `best_params` —que es lo que mira panorama— a
    propósito: `best_params` queda vacío justo en las que murieron DENTRO del
    optimizador, y por eso panorama necesita además una heurística sobre el
    texto del veto. `param_space` lo escribe el Coder al compilar, así que su
    presencia es exactamente "superó el Coder". Medido contra `sessions`, el
    error de la regla era menor al 1 % ANTES del laboratorio v2 (Part A,
    decisions/0148, H9): tras Part A, el gate de estrés de costes dentro de
    muestra (session.py, ajuste) y la comprobación de stop inerte pueden vetar
    una estrategia sin que exista fila en `validation_reports`, así que esos
    casos también caen en "optimizador" (llegaron a declarar grilla pero no
    pasaron el ajuste), igual que antes de Part A. La cifra de error no se
    remidió después de ese cambio.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

from team_agent.config.mercado_disponible import TIMEFRAMES

# Los 33 prefijos observados en el control, agrupados en diez familias. El
# prefijo es `idea.type[:4].upper()` (graph/session.py), no `ideas.strategy_type`,
# que es prosa libre del modelo y no casa por texto. Lo que no esté aquí cae en
# "otros": la tabla nunca va a estar completa porque el tipo lo escribe el
# modelo, y una familia "otros" visible es mejor que un KeyError a mitad de
# sesión.
FAMILIA_POR_PREFIJO: dict[str, str] = {
    "PAIR": "pares", "SPRE": "pares", "STAT": "pares", "ARBI": "pares", "RELA": "pares",
    "PARE": "pares", "VALO": "pares",
    "MEAN": "reversion", "REVE": "reversion", "EXHA": "reversion",
    "TREN": "tendencia", "MOME": "tendencia", "SEGU": "tendencia",
    "BREA": "ruptura", "RUPT": "ruptura",
    "VOLA": "volatilidad",
    "INTR": "intradia", "PATR": "intradia", "GAP": "intradia",
    "CALE": "calendario", "SEAS": "calendario", "WEEK": "calendario",
    "OVER": "primas", "CARR": "primas", "PRIM": "primas", "RISK": "primas",
    "LIQU": "liquidez", "MICR": "liquidez",
}

FAMILIAS: tuple[str, ...] = (
    "tendencia", "reversion", "ruptura", "volatilidad", "primas",
    "intradia", "calendario", "pares", "liquidez", "otros")

# En qué etapa murió. No incluye "aprobada": esa es la cuarta salida y se
# cuenta aparte, porque no es una muerte.
ETAPAS: tuple[str, ...] = ("coder", "optimizador", "evaluacion")

# Clase de activo -> código corto para la etiqueta de un par. Las dos clases de
# índice se funden: la distinción us/intl no cambia cómo se comporta una pata
# de un spread, y separarlas partiría celdas ya escasas.
_CLASE_CORTA = {"forex": "fx", "index_us": "idx", "index_intl": "idx",
                "metals": "met", "energy": "ene",
                # La ampliación del universo (decisions/0131).
                "stocks_us": "acc", "crypto": "cri"}


def familia_de(prefijo: str) -> str:
    """La familia de un prefijo de id. Lo desconocido cae en "otros"."""
    return FAMILIA_POR_PREFIJO.get((prefijo or "").upper(), "otros")


def _clase_de(symbol: str) -> str:
    from team_agent.config.universe import BY_SYMBOL

    inst = BY_SYMBOL.get(symbol.lower())
    return _CLASE_CORTA.get(inst.asset_class, "otro") if inst else "otro"


def instrumento_agregado(symbol: str) -> str:
    """El instrumento tal cual, o la clase de activo de las dos patas de un par.

    Hay 35 instrumentos sueltos y cientos de pares posibles. Sin agregar, cada
    par sería su propia celda con dos o tres envíos y el mapa no diría nada de
    los pares. Las dos clases se ordenan para que `gbpusd-eurusd` y
    `eurusd-gbpusd` no produzcan celdas distintas.
    """
    s = (symbol or "").lower()
    if "-" not in s:
        return s
    a, _, b = s.partition("-")
    return "par:" + "/".join(sorted((_clase_de(a), _clase_de(b))))


@dataclass(frozen=True)
class Celda:
    """Una combinación familia x timeframe x instrumento, con su embudo."""

    familia: str
    timeframe: str
    instrumento: str
    envios: int
    aprobadas: int
    coder: int
    optimizador: int
    evaluacion: int


@dataclass(frozen=True)
class OrigenFundido:
    """De dónde sale un mapa que lleva fundido el del control (decisions/0151).

    `hasta_base` es S0, una sesión DEL CONTROL; `hasta_propia` es la última
    sesión del equipo que lo lee. Son numeraciones distintas y el encabezado
    del bloque las nombra por separado (H7).
    """

    team_base: str
    hasta_base: int
    # `None`: el mapa propio no entró (sin base propia, o su consulta falló).
    hasta_propia: int | None


@dataclass(frozen=True)
class MapaTerreno:
    team: str
    hasta_sesion: int
    celdas: tuple[Celda, ...] = ()
    # Solo cambia cómo se titula el bloque; no entra en la igualdad, que
    # compara recuentos.
    fundido: OrigenFundido | None = field(default=None, compare=False)


def etapa_sql() -> str:
    """El `CASE` que infiere la etapa. Aparte para poder testearlo y citarlo."""
    return """
        CASE
          WHEN s.status IN ('ACTIVE', 'DORMANT') THEN 'aprobada'
          WHEN EXISTS (SELECT 1 FROM validation_reports v WHERE v.strategy_id = s.id)
               THEN 'evaluacion'
          WHEN s.param_space IS NOT NULL AND TRIM(s.param_space) NOT IN ('', '{}')
               THEN 'optimizador'
          ELSE 'coder'
        END
    """


def mapa_de_terreno(conn, team: str, hasta_sesion: int) -> MapaTerreno:
    """Una sola consulta agregada; el resto se junta en Python.

    `hasta_sesion` es INCLUSIVO y quien llama pasa `session_number - 1`: el
    mapa que ve una sesión no puede contener lo que esa sesión está enviando,
    o el reparto se estaría mirando a sí mismo.

    `SUBSTR(id, 1, INSTR(id, '_') - 1)` recupera el prefijo sin suponer que
    mide cuatro caracteres: `type='gap_'` produce ids `GAP__...` y un
    `SUBSTR(id, 1, 4)` devolvería `GAP_`.
    """
    sql = f"""
        SELECT UPPER(SUBSTR(s.id, 1, INSTR(s.id, '_') - 1)) AS prefijo,
               LOWER(s.symbol)    AS symbol,
               LOWER(s.timeframe) AS timeframe,
               {etapa_sql()}      AS etapa,
               COUNT(*)           AS n
        FROM strategies s
        WHERE s.team = ? AND s.session_num <= ?
        GROUP BY prefijo, symbol, timeframe, etapa
    """
    acumulado: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"aprobada": 0, "coder": 0, "optimizador": 0, "evaluacion": 0})
    for fila in conn.execute(sql, (team, hasta_sesion)):
        prefijo, symbol, timeframe, etapa, n = (
            fila[0] or "", fila[1] or "", fila[2] or "", fila[3], int(fila[4]))
        # Los 15 ids anómalos (`GAP__symbol_tf_hash`) dejan el símbolo vacío y
        # el timeframe con el símbolo dentro. Filtrar por el timeframe canónico
        # los descarta sin necesidad de una lista de ids.
        if timeframe not in TIMEFRAMES or not symbol:
            continue
        acumulado[(familia_de(prefijo), timeframe, instrumento_agregado(symbol))][etapa] += n

    celdas = tuple(sorted(
        (Celda(familia=f, timeframe=t, instrumento=i,
               envios=sum(d.values()), aprobadas=d["aprobada"],
               coder=d["coder"], optimizador=d["optimizador"], evaluacion=d["evaluacion"])
         for (f, t, i), d in acumulado.items()),
        key=lambda c: (-c.envios, c.familia, c.timeframe, c.instrumento)))
    return MapaTerreno(team=team, hasta_sesion=hasta_sesion, celdas=celdas)


def fundir(*mapas: MapaTerreno) -> MapaTerreno:
    """Suma varios mapas celda a celda.

    Existe para la semilla de la mesa (decisions/0151): en S0 la mesa ve su
    propio mapa MÁS el del control, para que los dos brazos arranquen sabiendo
    lo mismo y diverjan después.
    """
    acumulado: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for m in mapas:
        for c in m.celdas:
            a = acumulado[(c.familia, c.timeframe, c.instrumento)]
            a[0] += c.envios
            a[1] += c.aprobadas
            a[2] += c.coder
            a[3] += c.optimizador
            a[4] += c.evaluacion
    celdas = tuple(sorted(
        (Celda(f, t, i, *a) for (f, t, i), a in acumulado.items()),
        key=lambda c: (-c.envios, c.familia, c.timeframe, c.instrumento)))
    return MapaTerreno(
        team="+".join(dict.fromkeys(m.team for m in mapas)) or "",
        hasta_sesion=max((m.hasta_sesion for m in mapas), default=0),
        celdas=celdas)


# Topes de presentación del bloque. No son configuración del experimento: son
# lo que hace que el bloque quepa en ~40 líneas y se siga leyendo.
MAX_SIN_EXPLORAR_POR_TF = 8
MAX_FAMILIAS_VACIAS = 10

_CIERRE = ("Léelo como un mapa: muchos envíos y ninguna aprobada es terreno estéril "
           "salvo razón nueva; sin explorar es una apuesta con información cero.")


def _pct(n: int, total: int) -> int:
    """Porcentaje ENTERO. Los decimales están prohibidos en este bloque."""
    return round(100 * n / total) if total else 0


def _encabezado(mapa) -> str:
    """La primera línea del bloque.

    Un mapa fundido con el del control (decisions/0151) no puede decir "hasta
    la sesión N" a secas: N sería S0, una sesión del control, y la mesa leería
    que lleva N sesiones. Nombra las dos partes por separado (H7).
    """
    origen = getattr(mapa, "fundido", None)
    if origen is None:
        return (f"MAPA DEL TERRENO (recuentos de lo que el equipo ya envió, hasta la "
                f"sesión {mapa.hasta_sesion}; no son órdenes)")
    if origen.hasta_propia is None:
        propias = "sin el recuento de las sesiones propias"
    elif origen.hasta_propia > 0:
        propias = f"más las sesiones propias hasta la {origen.hasta_propia}"
    else:
        propias = "todavía sin sesiones propias"
    return (f"MAPA DEL TERRENO (recuentos de lo ya enviado: el equipo de control hasta su "
            f"sesión {origen.hasta_base}, {propias}; no son órdenes)")


def describir_terreno(mapa, *, max_celdas=None, min_envios=None,
                      umbral_sin_explorar=None) -> str:
    """El mapa en ~40 líneas, con solo enteros. `""` si no hay nada que contar.

    Tres capas, de lo general a lo concreto:
      1. familia x timeframe — para ver de un vistazo dónde está el presupuesto
         y dónde está el rendimiento, que hoy nadie del equipo puede ver.
      2. las celdas más probadas, con el reparto de muertes por etapa: una
         celda que muere en el Coder dice algo muy distinto de una que muere
         evaluando.
      3. lo poco o nada explorado, que es la otra mitad de la información: sin
         esto el bloque solo empujaría al rebaño hacia lo que ya funciona.
         Dentro de cada timeframe, los instrumentos se listan por envíos
         ascendente (el menos explorado primero, empate estable por nombre):
         con el tope de líneas, un orden alfabético dejaría afuera al
         instrumento con CERO envíos a favor de uno alfabéticamente anterior
         pero ya tocado un par de veces (H8).

    El cierre nombra las dos lecturas posibles y deja la decisión en el equipo:
    es contexto, no una orden. Es la misma redacción que los vetos
    (decisions/0007).
    """
    from team_agent.config.settings import (
        MAX_CELDAS_TERRENO, MIN_ENVIOS_CELDA, SIN_EXPLORAR_MAX)
    from team_agent.config.universe import BY_SYMBOL

    max_celdas = MAX_CELDAS_TERRENO if max_celdas is None else max_celdas
    min_envios = MIN_ENVIOS_CELDA if min_envios is None else min_envios
    umbral = SIN_EXPLORAR_MAX if umbral_sin_explorar is None else umbral_sin_explorar

    if not mapa.celdas:
        return ""

    lineas = [
        _encabezado(mapa),
        "  Por familia y timeframe — envíos→aprobadas",
    ]

    # --- Capa 1: familia x timeframe ---------------------------------------
    por_familia: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0]))
    for c in mapa.celdas:
        acc = por_familia[c.familia][c.timeframe]
        acc[0] += c.envios
        acc[1] += c.aprobadas
    orden = sorted(por_familia, key=lambda f: -sum(v[0] for v in por_familia[f].values()))
    for familia in orden:
        trozos = []
        for tf in reversed(TIMEFRAMES):
            e, a = por_familia[familia].get(tf, [0, 0])
            trozos.append(f"{tf} {e}→{a}" if e else f"{tf} —")
        lineas.append(f"    {familia:<12} " + " · ".join(trozos))

    # --- Capa 2: las celdas más probadas -----------------------------------
    # Orden defensivo: el tope tiene que quedarse con las más probadas aunque
    # quien armó el mapa no lo haya ordenado (mapa_de_terreno y fundir sí lo
    # hacen, pero un MapaTerreno puede construirse a mano).
    destacadas = sorted((c for c in mapa.celdas if c.envios >= min_envios),
                        key=lambda c: (-c.envios, c.familia, c.timeframe,
                                       c.instrumento))[:max_celdas]
    if destacadas:
        lineas.append("  Celdas más probadas — envíos→aprobadas; dónde mueren "
                      "(% de los envíos)")
        for c in destacadas:
            etiqueta = f"{c.familia} {c.timeframe} {c.instrumento}"
            izquierda = f"    {etiqueta:<26} {c.envios}→{c.aprobadas}"
            lineas.append(
                f"{izquierda:<46}coder {_pct(c.coder, c.envios)}"
                f" · optimizador {_pct(c.optimizador, c.envios)}"
                f" · evaluación {_pct(c.evaluacion, c.envios)}")

    # --- Capa 3: lo poco o nada explorado ----------------------------------
    envios_por_tf_instrumento: dict[tuple[str, str], int] = defaultdict(int)
    familias_vistas: set[str] = set()
    familia_tf_vistas: set[tuple[str, str]] = set()
    for c in mapa.celdas:
        envios_por_tf_instrumento[(c.timeframe, c.instrumento)] += c.envios
        familias_vistas.add(c.familia)
        familia_tf_vistas.add((c.familia, c.timeframe))

    cola: list[str] = []
    for tf in TIMEFRAMES:
        candidatos = [s for s in BY_SYMBOL
                      if envios_por_tf_instrumento[(tf, s)] <= umbral]
        # H8: menos envíos primero (lo menos explorado), empate estable por
        # nombre — no el orden alfabético plano del universo.
        flojos = sorted(candidatos, key=lambda s: (envios_por_tf_instrumento[(tf, s)], s))
        if flojos:
            resto = ", ..." if len(flojos) > MAX_SIN_EXPLORAR_POR_TF else ""
            cola.append(f"    {tf}: " + ", ".join(flojos[:MAX_SIN_EXPLORAR_POR_TF]) + resto)
    vacias = [f"{f} {tf}" for f in sorted(familias_vistas) for tf in TIMEFRAMES
              if (f, tf) not in familia_tf_vistas]
    if vacias:
        resto = ", ..." if len(vacias) > MAX_FAMILIAS_VACIAS else ""
        cola.append("    familias sin probar: "
                    + ", ".join(vacias[:MAX_FAMILIAS_VACIAS]) + resto)
    if cola:
        lineas.append(f"  Poco o nada explorado (<= {umbral} envíos)")
        lineas.extend(cola)

    lineas.append(_CIERRE)
    return "\n".join(lineas)


def cobertura_por_ambito(conn, team: str, desde_sesion: int) -> dict[tuple[str, str], int]:
    """Cuántos envíos recibió cada (symbol, timeframe) desde una sesión.

    Es lo que decide si una regla está DORMIDA: su ámbito lleva la ventana
    entera sin un solo envío, así que no puede estar guiando nada y sale antes
    que una regla viva con menos respaldo (decisions/0149).
    """
    sql = ("SELECT LOWER(symbol), LOWER(timeframe), COUNT(*) FROM strategies"
           " WHERE team = ? AND session_num >= ? GROUP BY 1, 2")
    return {(s, t): int(n) for s, t, n in conn.execute(sql, (team, desde_sesion))
            if t in TIMEFRAMES and s}


def terreno_de_la_sesion(store, team: str, session_number: int, modo_memoria: str,
                         base: MapaTerreno | None = None
                         ) -> tuple[MapaTerreno | None, str | None]:
    """El mapa y su texto para una sesión, calculados UNA vez al principio.

    `hasta_sesion = session_number - 1`: lo que la sesión envíe no puede entrar
    en lo que ella misma ve, o el reparto se estaría mirando a sí mismo
    (decisions/0148). La consulta va bajo `store._lock` porque la conexión es
    la misma que después comparten los hilos de la sesión.

    `base` es el mapa congelado del control con el que arranca la mesa
    (decisions/0151): se funde con el propio.

    Devuelve `(None, None)` en los brazos que no ven el terreno —ni siquiera se
    consulta la base— y texto `None` si el mapa queda vacío, para que el
    prompt no lleve un encabezado sin nada debajo.

    Un fallo al consultar o fundir (base bloqueada, esquema cambiado) no tumba
    la sesión (decisions/0073): se registra y se sigue con la semilla sola si
    la hay, sin mapa si no. El mapa es contexto, no una condición para correr.
    """
    from team_agent.config.memoria import ve_terreno

    if not ve_terreno(modo_memoria):
        return None, None
    propio = False
    try:
        mapas = []
        conn = getattr(store, "conn", None)
        if conn is not None:
            with store._lock:
                mapas.append(mapa_de_terreno(conn, team, hasta_sesion=session_number - 1))
            propio = True
        if base is not None:
            mapas.append(base)
        if not mapas:
            return None, None
        mapa = mapas[0] if len(mapas) == 1 else fundir(*mapas)
    except Exception as exc:  # noqa: BLE001 — decisions/0073
        from team_agent.logging_setup import get_logger

        get_logger("terreno").error(
            "mapa de terreno de la sesión %d: %s: %s — %s", session_number,
            type(exc).__name__, str(exc)[:120],
            "se sigue con la semilla sola" if base is not None else "la sesión sigue sin mapa")
        if base is None:
            return None, None
        mapa = base
    if base is not None:
        # H7: el encabezado nombra S0 como sesión del control, no de la mesa.
        mapa = replace(mapa, fundido=OrigenFundido(
            base.team, base.hasta_sesion, session_number - 1 if propio else None))
    return mapa, (describir_terreno(mapa) or None)


# La etiqueta del instrumento en una marginal familia x timeframe.
INSTRUMENTO_TODOS = "todos"


def familia_de_tipo(tipo: str) -> str:
    """La familia del `type` de una idea, como lo escribe quien propone.

    Aplica la misma regla que forma el prefijo del id (`idea.type[:4].upper()`,
    cortado en el primer `_` para que `gap_fill` dé `GAP` y no `GAP_`), así que
    una hipótesis cae en la misma celda en la que caerá su envío. Acepta
    también el nombre de una familia, que es como la nombra el propio mapa.
    """
    t = (tipo or "").strip()
    if t.lower() in FAMILIAS:
        return t.lower()
    return familia_de(t[:4].upper().split("_")[0])


def celda_de(mapa: MapaTerreno, familia: str, timeframe: str, instrumento: str) -> Celda | None:
    """La celda exacta, o `None` si nunca se envió nada ahí."""
    for c in mapa.celdas:
        if (c.familia, c.timeframe, c.instrumento) == (familia, timeframe, instrumento):
            return c
    return None


def marginal(mapa: MapaTerreno, familia: str, timeframe: str) -> Celda | None:
    """La familia en un timeframe, sumando todos los instrumentos.

    Es la lectura que sostiene una celda con pocos envíos: tres intentos en
    ndx 4h no dicen nada, pero ochenta de tendencia en 4h sí.
    """
    celdas = [c for c in mapa.celdas if c.familia == familia and c.timeframe == timeframe]
    if not celdas:
        return None
    return Celda(familia, timeframe, INSTRUMENTO_TODOS,
                 sum(c.envios for c in celdas), sum(c.aprobadas for c in celdas),
                 sum(c.coder for c in celdas), sum(c.optimizador for c in celdas),
                 sum(c.evaluacion for c in celdas))
