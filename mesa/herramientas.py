"""Las herramientas de la mesa, como funciones puras sobre el contexto.

El servidor MCP (mesa/servidor.py) las envuelve; aquí no hay nada de red, así
que se testean llamándolas directamente. Ninguna corre backtests: el único
contacto con el precio es `procesar_idea`, el laboratorio del control.
"""
from __future__ import annotations

import logging
import math

from pydantic import BaseModel, ConfigDict, ValidationError

from mesa.config import PARAM_HINTS_MAX_CLAVES, PARAM_HINTS_MAX_VALORES, PARAM_HINTS_MIN_VALORES
from mesa.ficha import FichaInstrumento, ficha_instrumento
from mesa.reparto import SIN_MAPA, celda_de_idea, estado_del_reparto
from mesa.saneado import ResultadoLaboratorio, decision_de, sanear, sin_envio
from team_agent.agents.motivos import motivo_para_el_equipo
from team_agent.agents.orchestrator import portfolio_summary
from team_agent.agents.researcher import instrumentos_no_disponibles, signature
from team_agent.agents.terreno import (
    celda_de, familia_de_tipo, instrumento_agregado, marginal)
from team_agent.config.memoria import ve_reglas, ve_terreno, ve_vetos
from team_agent.graph.session import DROPPED_AT_ERROR, StrategyOutcome, procesar_idea
from team_agent.llm.client import SinSaldo
from team_agent.schemas.strategy import StrategyIdea

log = logging.getLogger(__name__)

VETOS_VISIBLES = 15  # los mismos que ve el Researcher del control

# Vetos del mismo ámbito que devuelve `consultar_vecindario`. Pocos a propósito:
# es una consulta puntual antes de gastar un envío, no el volcado de memoria.
VETOS_VECINDARIO = 5


class VetoVisible(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nombre: str
    tipo: str
    symbol: str
    timeframe: str
    motivo: str


class MemoriaVisible(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resumen: str
    vetos: list[VetoVisible]
    reglas: list[str]
    envios_restantes: int
    # El mapa de terreno en texto, solo enteros (decisions/0148). "" en los
    # brazos que no lo ven.
    terreno: str = ""
    # Cómo va el reparto de ESTA sesión (decisions/0155); "" si no hay mapa.
    reparto_de_la_sesion: str = ""


def _veto_visible(v, *, symbol: str | None = None, timeframe: str | None = None) -> VetoVisible:
    """El `VetoVisible` de un `VetoRecord`, con el texto libre del juez oculto
    igual en las dos herramientas (H2): un veto que no lo gatilló el propio
    laboratorio (`auto_veto_triggered=False`) pudo escribirlo un Risk Manager
    consultado que vio el tramo de evaluación."""
    return VetoVisible(
        nombre=v.strategy_name, tipo=v.strategy_type,
        symbol=symbol if symbol is not None else str(v.scope.get("symbol", "?")),
        timeframe=timeframe if timeframe is not None else str(v.scope.get("timeframe", "?")),
        motivo=motivo_para_el_equipo(v.veto_reason, texto_libre=not v.auto_veto_triggered))


# La misma marca que ven el Researcher y el Mejorador (researcher.py, mejorador.py).
REFUTADA = "[REFUTADA POR LA PROPIA BASE APROBADA] "


def _etiqueta_regla(r) -> str:
    return (REFUTADA if r.refuted_by_own_base else "") + r.pattern


def _simbolo_canonico(symbol) -> str:
    """Minúsculas y, en un par, las dos patas ordenadas: `gbpusd-eurusd` y
    `eurusd-gbpusd` son el mismo ámbito."""
    s = str(symbol or "").strip().lower()
    if "-" not in s:
        return s
    a, _, b = s.partition("-")
    return "-".join(sorted((a, b)))


def consultar_memoria(ctx) -> MemoriaVisible:
    """Exactamente lo que ve el Researcher del control: vetos saneados y
    reglas, más los recuentos agregados del Orchestrator. Nunca nombres de
    aprobadas (decisions/0056)."""
    m = ctx.memory
    vetos = []
    if ve_vetos(ctx.modo_memoria):
        vetos = [_veto_visible(v) for v in m.vetoed_strategies[-VETOS_VISIBLES:]]
    reglas = []
    if ve_reglas(ctx.modo_memoria):
        reglas = [_etiqueta_regla(r)
                  for r in m.design_rules]
    terreno = ""
    if ve_terreno(ctx.modo_memoria):
        terreno = getattr(ctx, "terreno_texto", None) or ""
    reparto = ""
    if ctx.cuotas is not None:
        with ctx.lock:
            enviadas = list(ctx.celdas_enviadas.values())
        reparto = estado_del_reparto(enviadas, ctx.cuotas)
    return MemoriaVisible(resumen=portfolio_summary(m), vetos=vetos, reglas=reglas,
                          envios_restantes=ctx.envios_restantes, terreno=terreno,
                          reparto_de_la_sesion=reparto)


class CeldaVisible(BaseModel):
    """Una celda del mapa, solo con enteros (decisions/0148)."""

    model_config = ConfigDict(extra="forbid")
    familia: str
    timeframe: str
    instrumento: str
    envios: int
    aprobadas: int
    mueren_coder: int
    mueren_optimizador: int
    mueren_evaluacion: int

    @classmethod
    def de(cls, c) -> "CeldaVisible":
        return cls(familia=c.familia, timeframe=c.timeframe, instrumento=c.instrumento,
                   envios=c.envios, aprobadas=c.aprobadas, mueren_coder=c.coder,
                   mueren_optimizador=c.optimizador, mueren_evaluacion=c.evaluacion)


class VecindarioVisible(BaseModel):
    """Lo que el equipo ya sabe de un ámbito antes de gastar un envío.

    `celda` es `None` con `disponible=True` cuando nunca se envió nada ahí: eso
    también es información. Con `disponible=False` el brazo no ve el terreno.
    """

    model_config = ConfigDict(extra="forbid")
    celda: CeldaVisible | None
    familia_en_timeframe: CeldaVisible | None
    reglas: list[str]
    vetos: list[VetoVisible]
    disponible: bool


def consultar_vecindario(ctx, symbol: str, timeframe: str, tipo: str) -> VecindarioVisible:
    """La celda de una hipótesis, su marginal familia x timeframe, las reglas
    que la alcanzan y los últimos vetos del mismo instrumento y timeframe.

    Sirve desde `ctx.terreno`, el mapa que la sesión calculó al empezar: NO
    consulta la base. Así no compite por `store._lock` con los envíos en
    vuelo y devuelve lo mismo que vio quien propone (decisions/0150). Cada
    mitad respeta su interruptor del brazo, igual que `consultar_memoria`.
    """
    s = (symbol or "").strip().lower()
    tf = (timeframe or "").strip().lower()
    mapa = getattr(ctx, "terreno", None)
    disponible = ve_terreno(ctx.modo_memoria) and mapa is not None

    celda = familia_tf = None
    if disponible:
        familia = familia_de_tipo(tipo)
        c = celda_de(mapa, familia, tf, instrumento_agregado(s))
        mf = marginal(mapa, familia, tf)
        celda = CeldaVisible.de(c) if c else None
        familia_tf = CeldaVisible.de(mf) if mf else None

    reglas = []
    if ve_reglas(ctx.modo_memoria):
        reglas = [_etiqueta_regla(r)
                  for r in ctx.memory.design_rules if r.alcanza(s, tf)]

    vetos = []
    if ve_vetos(ctx.modo_memoria):
        canonico = _simbolo_canonico(s)
        del_ambito = [v for v in ctx.memory.vetoed_strategies
                      if _simbolo_canonico(v.scope.get("symbol", "")) == canonico
                      and str(v.scope.get("timeframe", "")).lower() == tf]
        vetos = [_veto_visible(v, symbol=s, timeframe=tf)
                 for v in del_ambito[-VETOS_VECINDARIO:]]

    return VecindarioVisible(celda=celda, familia_en_timeframe=familia_tf,
                             reglas=reglas, vetos=vetos, disponible=disponible)


def ficha(ctx, symbol: str, timeframe: str) -> FichaInstrumento:
    """La ficha, de la caché si ya se calculó en esta sesión.

    Se calcula FUERA del candado (lee parquet; no puede bloquear los envíos).
    Si dos hilos la piden a la vez se calcula dos veces y gana la primera: es
    determinista, así que da igual cuál."""
    clave = (symbol.lower(), timeframe)
    with ctx.lock:
        ctx.n_fichas += 1
        hecha = ctx.fichas.get(clave)
        if hecha is not None:
            ctx.n_fichas_en_cache += 1
            return hecha
    nueva = ficha_instrumento(ctx.datos, clave[0], timeframe)
    with ctx.lock:
        return ctx.fichas.setdefault(clave, nueva)


class FichasVisibles(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fichas: list[FichaInstrumento]
    errores: list[str]


def fichas(ctx, pares: list[dict]) -> FichasVisibles:
    """Varias fichas en una sola llamada; un par que falla no tira a los demás."""
    hechas, errores = [], []
    for par in pares:
        symbol, timeframe = str(par.get("symbol", "")), str(par.get("timeframe", ""))
        try:
            hechas.append(ficha(ctx, symbol, timeframe))
        except Exception as exc:  # noqa: BLE001 — el motivo real es lo que el modelo necesita
            errores.append(f"{symbol} {timeframe}: {type(exc).__name__}: {exc}")
    return FichasVisibles(fichas=hechas, errores=errores)


def problemas_de_param_hints(hints: dict) -> list[str]:
    """Qué le falta a `param_hints` para ser la grilla que el laboratorio optimiza.

    Lista vacía = vale. `{}` vale: una idea sin parámetros libres es legítima.
    `bool` no cuenta como número aunque Python lo trate como `int`; `NaN`/`inf`
    tampoco (H11)."""
    problemas = []
    if len(hints) > PARAM_HINTS_MAX_CLAVES:
        problemas.append(f"{len(hints)} claves; como máximo {PARAM_HINTS_MAX_CLAVES} parámetros libres")
    for clave, valor in hints.items():
        if str(clave).startswith("_"):
            problemas.append(f"'{clave}': una clave que empieza con _ no es un parámetro")
        elif not isinstance(valor, list):
            problemas.append(f"'{clave}': el valor es {type(valor).__name__}, tiene que ser una lista "
                             "de números (una constante va en entry_condition/exit_condition)")
        elif not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in valor):
            problemas.append(f"'{clave}': la lista tiene valores que no son números")
        elif not PARAM_HINTS_MIN_VALORES <= len(valor) <= PARAM_HINTS_MAX_VALORES:
            problemas.append(f"'{clave}': {len(valor)} valores; tienen que ser entre "
                             f"{PARAM_HINTS_MIN_VALORES} y {PARAM_HINTS_MAX_VALORES}")
    return problemas


# Las decisiones que cuentan como "caída" para abrir una celda saturada: las
# mismas que pasan por el forense. Un error, una aprobada o una iteración no.
CAIDAS_ITERABLES = frozenset({"caida_en_coder", "caida_en_optimizador", "vetada"})


def _caida_de_la_sesion(ctx, iteracion_de: str):
    """(outcome, None) si `iteracion_de` es una caída de ESTA sesión que no es
    a su vez una iteración; si no, (None, por qué no vale).

    Rige para cualquier `iteracion_de` no vacío, caiga donde caiga la idea
    nueva: si no, un id mal escrito o el de una aprobada quedaría registrado
    como iteración y falsearía la métrica. Se llama con `ctx.lock` tomado: lee
    `_outcomes` directamente (la propiedad `outcomes` toma el candado, que no
    es reentrante)."""
    for n, o in ctx._outcomes.items():
        if o.strategy_id != iteracion_de:
            continue
        decision = decision_de(o)
        if decision not in CAIDAS_ITERABLES:
            return None, (f"iteracion_de: {iteracion_de} terminó como {decision}; solo se itera "
                          "un envío caído (caida_en_coder, caida_en_optimizador o vetada)")
        if n in ctx.iteraciones:
            return None, (f"iteracion_de: {iteracion_de} ya era una iteración, y nunca se itera "
                          "una iteración")
        return o, None
    return None, f"iteracion_de: {iteracion_de} no es un envío de esta sesión"


def _caida_iterable(ctx, iteracion_de: str | None, clave) -> bool:
    """¿`iteracion_de` es una caída de ESTA sesión, no una iteración, de la
    misma familia y el mismo instrumento agregado que la idea nueva?

    El timeframe puede cambiar: el forense recomienda subirlo cuando los
    costes se comen el beneficio. Con `ctx.lock` tomado."""
    if not iteracion_de:
        return False
    o, _ = _caida_de_la_sesion(ctx, iteracion_de)
    if o is None:
        return False
    origen = celda_de_idea(o.idea)
    return (origen[0], origen[2]) == (clave[0], clave[2])


def _tomar_cupo_saturado(ctx, iteracion_de: str | None, clave) -> str | None:
    """None si el envío puede entrar en la celda saturada (y deja tomados el
    cupo de la sesión y el de la celda); si no, el motivo del rechazo. Duro a
    propósito (decisions/0155): como máximo `saturadas_max` por sesión y uno
    por celda saturada."""
    with ctx.lock:
        if not _caida_iterable(ctx, iteracion_de, clave):
            ctx.n_celda_saturada += 1
            return ("celda saturada (muchos envíos y ninguna aprobada): solo entra como "
                    "iteración de un envío caído de esta sesión, pasando su strategy_id en "
                    "iteracion_de; iteracion_de debe ser una caída de esta sesión, no una "
                    "aprobada ni un error ni una iteración, de la misma familia e instrumento")
        if ctx.saturadas_usadas >= ctx.cuotas.saturadas_max:
            ctx.n_celda_saturada += 1
            return (f"celda saturada: ya se usaron los {ctx.cuotas.saturadas_max} envíos a celdas "
                    "saturadas de esta sesión")
        if clave in ctx.celdas_saturadas_tomadas:
            ctx.n_celda_saturada += 1
            return "celda saturada: ya hubo un envío a esta celda saturada en esta sesión"
        ctx.saturadas_usadas += 1
        ctx.celdas_saturadas_tomadas.add(clave)
        return None


def _devolver_cupo_saturado(ctx, clave) -> None:
    """Deshace `_tomar_cupo_saturado` de un envío que no gastó. Con `ctx.lock`."""
    ctx.saturadas_usadas -= 1
    ctx.celdas_saturadas_tomadas.discard(clave)


def enviar_al_laboratorio(ctx, idea: dict, iteracion_de: str | None = None) -> ResultadoLaboratorio:
    """Una idea entera por el laboratorio del control. Gasta un envío si llega."""
    if ctx.cerrando:
        return sin_envio("presupuesto_agotado", "la sesión está cerrando", 0)
    try:
        obj = StrategyIdea.model_validate(idea)
    except ValidationError as exc:
        faltan = sorted({str(e["loc"][0]) for e in exc.errors() if e.get("loc")})
        with ctx.lock:
            ctx.n_idea_invalida += 1
        return sin_envio("idea_invalida", f"la idea no cumple el esquema; revisar: {', '.join(faltan)}",
                         ctx.envios_restantes)
    problemas = problemas_de_param_hints(obj.param_hints)
    if problemas:
        with ctx.lock:
            ctx.n_idea_invalida += 1
        return sin_envio("idea_invalida", "param_hints: " + "; ".join(problemas),
                         ctx.envios_restantes)
    faltantes = instrumentos_no_disponibles(obj)
    if faltantes:
        with ctx.lock:
            ctx.n_fuera_universo += 1
        return sin_envio("fuera_del_universo",
                         f"instrumentos fuera del universo: {', '.join(faltantes)}", ctx.envios_restantes)
    clave = celda_de_idea(obj)
    categoria = ctx.reparto.categoria(clave) if ctx.reparto is not None else SIN_MAPA
    saturada = categoria == "saturada"
    if saturada:
        motivo = _tomar_cupo_saturado(ctx, iteracion_de, clave)
        if motivo:
            return sin_envio("celda_saturada", motivo, ctx.envios_restantes)
    elif iteracion_de:
        with ctx.lock:
            _, motivo = _caida_de_la_sesion(ctx, iteracion_de)
            if motivo:
                ctx.n_idea_invalida += 1
        if motivo:
            return sin_envio("idea_invalida", motivo, ctx.envios_restantes)
    firma = signature(obj)
    # `envios_restantes` se lee ANTES de tomar `ctx.lock`: es un `threading.Lock`
    # normal, no reentrante, y la propia propiedad vuelve a tomarlo por dentro
    # (vía `envios_usados`) — pedirlo de nuevo aquí abajo dejaría el hilo
    # esperándose a sí mismo.
    restantes = ctx.envios_restantes
    with ctx.lock:
        if firma in ctx.evaluadas:
            ctx.n_duplicadas += 1
            if saturada:
                _devolver_cupo_saturado(ctx, clave)    # no gastó: devuelve el cupo
            return sin_envio("duplicada", "misma lógica de entrada y salida que una ya evaluada",
                             restantes)
        ctx.evaluadas.add(firma)
    n = ctx.reservar_envio()
    if n is None:
        # El presupuesto se agotó entre el chequeo de duplicada y la reserva:
        # esta idea no gastó ningún envío, así que su firma no debe quedar
        # marcada como evaluada — si no, un reenvío se vería, erróneamente,
        # como "duplicada" en lugar de "presupuesto_agotado".
        with ctx.lock:
            ctx.evaluadas.discard(firma)
            if saturada:
                _devolver_cupo_saturado(ctx, clave)
        return sin_envio("presupuesto_agotado", "no quedan envíos en esta sesión", 0)
    with ctx.lock:
        ctx.celdas_enviadas[n] = (clave, categoria)
        if iteracion_de:
            ctx.iteraciones[n] = iteracion_de
    if ctx.store is not None:
        try:
            ctx.store.record_ideas([obj], signature)
        except Exception:
            # El envío ya está reservado y la idea va a procesarse igual: que
            # falle el registro de "pendiente" no puede perder el resultado.
            log.warning("no se pudo anotar la idea pendiente (firma %s)", firma, exc_info=True)
    with ctx.semaforo:
        try:
            outcome = procesar_idea(obj, ctx.datos, ctx.clients, ctx.memory, ctx.session_number,
                                    ctx.store, n=n, total=ctx.presupuesto,
                                    market_regime=ctx.market_regime,
                                    modo_debate=ctx.modo_debate, modo_stop=ctx.modo_stop)
        except SinSaldo:
            raise
        except Exception as exc:  # noqa: BLE001 — igual que `_una` en run_session
            outcome = StrategyOutcome(idea=obj, strategy_id=f"ERROR_{n}")
            outcome.dropped_at = DROPPED_AT_ERROR
            outcome.reason = f"{type(exc).__name__}: {exc}"
        # Dentro del semáforo a propósito: `_drenar` (mesa/sesion.py) espera a
        # que los cupos queden libres para dar la sesión por cerrada, así que
        # todo lo que tenga que llegar a `ctx.outcomes` y al sidecar debe estar
        # escrito ANTES de soltar el cupo. Registrado afuera, un envío que
        # termina justo en el filo se perdería.
        ctx.registrar_outcome(n, outcome)
        if getattr(ctx, "experiment_dir", None):
            try:
                from mesa import persistencia
                persistencia.escribir_sidecar(ctx.experiment_dir, ctx.team, ctx.session_number,
                                              outcome, n, iteracion_de=iteracion_de)
            except Exception:
                # El envío ya está gastado y el outcome ya quedó registrado: un
                # fallo escribiendo el sidecar no puede reportarse como error de
                # este envío (infla `incoherencias` en el cierre de la sesión).
                log.warning("no se pudo escribir el sidecar de %s", outcome.strategy_id,
                            exc_info=True)
    # Las métricas del tramo de ajuste viajan en el outcome (decisions/0144):
    # ya no hace falta volver a la base ni tomar `store._lock` para leerlas.
    return sanear(outcome, ctx.envios_restantes)
