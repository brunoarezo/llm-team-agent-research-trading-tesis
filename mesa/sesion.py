"""Una sesión de la mesa autónoma: arranca el servidor, lanza al Líder, y
cierra igual que el control (memoria, aprendiz, portfolio).

Lo que la mesa produce sale por las herramientas hacia `ctx.outcomes`; el
informe del Líder es su declaración, y al cierre se cruza con el registro.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from mesa.agentes import prompt_inicial, prompt_reanudacion
from mesa.config import ENVIOS_EN_PARALELO
from mesa.contexto import ContextoMesa
from mesa.driver import ConfigLider, ResultadoLider, lanzar_lider
from mesa.informe import InformeMesa, reglas_candidatas_de
from mesa.metricas import MetricasMesa, medir
from mesa.persistencia import (escribir_registro, guardar_estado, leer_sidecar, outcome_desde,
                               ruta_estado, ruta_transcript)
from mesa.reparto import SIN_MAPA, celda_de_idea, clasificar, cuotas, texto_para_el_lider
from mesa.sembrar import mapa_de_la_semilla
from mesa.servidor import ServidorEnHilo, construir_servidor
from team_agent.agents.terreno import terreno_de_la_sesion
from team_agent.config.debate import MODO_POR_DEFECTO as MODO_DEBATE_POR_DEFECTO
from team_agent.config.debate import validar as validar_modo_debate
from team_agent.config.memoria import MODO_POR_DEFECTO as MODO_MEMORIA_POR_DEFECTO
from team_agent.config.memoria import validar as validar_modo_memoria
from team_agent.config.memoria import ve_terreno
from team_agent.config.preregistration import config_sha
from team_agent.config.settings import PORTFOLIO_CADA_N_SESIONES, PORTFOLIO_MIN_ESTRATEGIAS
from team_agent.config.stops import MODO_POR_DEFECTO as MODO_STOP_POR_DEFECTO
from team_agent.config.stops import validar as validar_modo_stop
from team_agent.graph.session import (
    DROPPED_AT_ERROR, SessionResult, cerrar_memoria, rehacer_portfolio)
from team_agent.logging_setup import get_logger

log = get_logger("mesa")

# Un envío corre `procesar_idea` y tarda minutos: es el margen para que los
# hilos en vuelo terminen al drenar (ver `_drenar`).
DRENADO_S = 30 * 60


@dataclass
class ResultadoMesa:
    session: SessionResult
    informe: InformeMesa | None
    lider: ResultadoLider
    n_envios: int
    n_revisiones: int
    n_descartadas: int
    incoherencias: int
    leader_session_id: str | None
    metricas: MetricasMesa | None = None


def _exponer_contexto(ctx: ContextoMesa) -> ContextoMesa:
    """Punto de enganche para los tests: devuelve el contexto tal cual."""
    return ctx


def _drenar(ctx: ContextoMesa, espera_s: float = DRENADO_S) -> None:
    """Espera a que no quede ningún envío corriendo en un hilo de fondo.

    Cuando el Líder termina (por las buenas, por timeout o por max_turns)
    puede haber hasta `ENVIOS_EN_PARALELO` llamadas a `enviar_al_laboratorio`
    todavía dentro de `ctx.semaforo`, en hilos del servidor MCP: `ctx.outcomes`
    no las ve hasta que cada una llame a `registrar_outcome`. Tomar los
    `ENVIOS_EN_PARALELO` cupos del semáforo es esperar, sin acoplarse a los
    hilos mismos, a que todas hayan terminado; si no se puede en el plazo, se
    sigue igual — mejor perder esos outcomes que colgar la sesión.
    """
    tomados = 0
    fin = time.monotonic() + espera_s
    try:
        for _ in range(ENVIOS_EN_PARALELO):
            restante = fin - time.monotonic()
            if restante <= 0 or not ctx.semaforo.acquire(timeout=restante):
                log.error("no se pudieron drenar los envíos en vuelo en %.0fs; "
                         "puede haber outcomes que no lleguen a memoria", espera_s)
                return
            tomados += 1
    finally:
        for _ in range(tomados):
            ctx.semaforo.release()


class SemillaIlegible(RuntimeError):
    """La base del control registrada en la semilla no se puede leer."""


def _mapa_de_la_semilla(semilla, session_number):
    """El mapa del control en S0. Si su base no se puede leer, la sesión NO
    arranca.

    La semilla existe para que los dos brazos empiecen viendo lo mismo
    (decisions/0151): seguir solo con el mapa de la mesa sería correr un
    punto de partida distinto del declarado sin que quede a la vista. El
    fallback de decisions/0073 queda solo para el mapa PROPIO de la mesa
    (`terreno_de_la_sesion`). Se comprueba antes de lanzar al Líder.
    """
    try:
        return mapa_de_la_semilla(semilla)
    except Exception as exc:  # noqa: BLE001 — se re-lanza con contexto
        raise SemillaIlegible(
            f"semilla de la sesión {session_number}: no se pudo leer el mapa del control "
            f"({semilla.base_db}): {type(exc).__name__}: {str(exc)[:120]}") from exc


def run_session_mesa(team, session_number, memory, clients, datos, presupuesto: int,
                     cfg_lider: ConfigLider, experiment_dir, store=None, market_regime=None,
                     modo_memoria=MODO_MEMORIA_POR_DEFECTO, modo_debate=MODO_DEBATE_POR_DEFECTO,
                     modo_stop=MODO_STOP_POR_DEFECTO, lanzar=lanzar_lider,
                     reanudar: dict | None = None, semilla=None) -> ResultadoMesa:
    validar_modo_memoria(modo_memoria)
    validar_modo_debate(modo_debate)
    validar_modo_stop(modo_stop)
    sha = config_sha()
    evaluadas = {s.idea_signature for s in memory.active_strategies + memory.dormant_strategies} | {
        v.idea_signature for v in memory.vetoed_strategies if v.idea_signature}
    # Una vez, bajo el candado del store y antes de lanzar al Líder: después
    # la conexión la comparten los hilos de los envíos (decisions/0148).
    # La semilla (decisions/0151): el mapa del control congelado en S0 se funde
    # con el de la mesa. Solo se lee la base del control si el brazo ve el
    # terreno.
    base = (_mapa_de_la_semilla(semilla, session_number)
            if semilla is not None and ve_terreno(modo_memoria) else None)
    mapa, terreno_texto = terreno_de_la_sesion(store, team, session_number, modo_memoria,
                                               base=base)
    ctx = ContextoMesa(datos=datos, clients=clients, memory=memory, store=store, team=team,
                       session_number=session_number, presupuesto=presupuesto,
                       modo_memoria=modo_memoria, modo_debate=modo_debate, modo_stop=modo_stop,
                       market_regime=market_regime, evaluadas=evaluadas, experiment_dir=experiment_dir,
                       terreno=mapa, terreno_texto=terreno_texto)
    ctx = _exponer_contexto(ctx)
    # El reparto (decisions/0155) se calcula DESPUÉS del enganche de los tests
    # y ANTES de reanudar: la reanudación necesita la clasificación para
    # restaurar el cupo. Solo en los brazos que ven el terreno: `terreno` ya
    # es None en los demás, y el `ve_terreno` lo deja dicho aquí también.
    plan = ""
    if ve_terreno(modo_memoria) and getattr(ctx, "terreno", None) is not None:
        ctx.reparto, ctx.cuotas = clasificar(ctx.terreno), cuotas(presupuesto)
        plan = texto_para_el_lider(ctx.terreno, ctx.cuotas, ctx.reparto)

    if reanudar:
        session_id, resume = reanudar["session_id"], True
        # El primer tramo ya gastó envíos y ya produjo aprobadas y vetos. Sin
        # recuperarlos de su sidecar, `ctx.outcomes` al cierre solo tendría los
        # del segundo tramo: los del primero no llegarían ni a
        # `anotar_en_memoria`, ni al aprendiz, ni a los totales de la memoria,
        # ni a `n_ideas_generated`/`n_approved` de la fila `sessions`.
        filas = leer_sidecar(experiment_dir, team, session_number)
        # El estado en disco puede haber quedado atrás del sidecar (el proceso
        # murió entre reservar el envío y reescribir `estado/`): manda el mayor.
        usados = max([int(reanudar.get("envios_usados", 0) or 0)]
                     + [int(f["n"]) for f in filas])
        for _ in range(usados):
            ctx.reservar_envio()
        for fila in filas:
            ctx.registrar_outcome(int(fila["n"]), outcome_desde(fila))
            ctx.evaluadas.add(fila["firma"])
            if fila.get("iteracion_de"):
                ctx.iteraciones[int(fila["n"])] = fila["iteracion_de"]
            clave = celda_de_idea(outcome_desde(fila).idea)
            categoria = ctx.reparto.categoria(clave) if ctx.reparto is not None else SIN_MAPA
            ctx.celdas_enviadas[int(fila["n"])] = (clave, categoria)
            if categoria == "saturada":
                ctx.saturadas_usadas += 1
                ctx.celdas_saturadas_tomadas.add(clave)
        log.info("reanudación: %d envíos ya usados, %d outcomes recuperados del sidecar",
                 ctx.envios_usados, len(filas))
        prompt = prompt_reanudacion(ctx.envios_restantes)
    else:
        session_id, resume = str(uuid.uuid4()), False
        prompt = prompt_inicial(session_number, presupuesto, plan)
    estado = ruta_estado(experiment_dir, team, session_number)
    guardar_estado(estado, {"session_id": session_id, "envios_usados": ctx.envios_usados})

    log.info("=" * 60)
    log.info("MESA sesión %d | equipo %s | presupuesto %d", session_number, team, presupuesto)
    with ServidorEnHilo(construir_servidor(ctx)) as srv:
        cfg = ConfigLider(**{**cfg_lider.__dict__, "mcp_url": srv.url})
        try:
            lider = lanzar(cfg, prompt, ruta_transcript(experiment_dir, team, session_number),
                           session_id, resume=resume)
        finally:
            guardar_estado(estado, {"session_id": session_id, "envios_usados": ctx.envios_usados})

    # `lider.session_id` es la sesión que el CLI reportó de verdad (puede
    # diferir si el proceso reanudó o el propio CLI la renombró): un segundo
    # `reanudar` tiene que apuntar a esa, no a la que se le pidió lanzar.
    guardar_estado(estado, {"session_id": lider.session_id or session_id,
                            "envios_usados": ctx.envios_usados})
    # A partir de acá la sesión está cerrando: una llamada tardía del CLI no
    # puede arrancar un envío nuevo mientras se drena (M6).
    ctx.cerrando = True
    _drenar(ctx)
    try:
        escribir_registro(experiment_dir, team, session_number, ctx.registro)
    except Exception as exc:  # noqa: BLE001 — la traza no puede tirar la sesión
        log.error("no se pudo escribir el registro de herramientas: %s", exc)

    outcomes = ctx.outcomes
    result = SessionResult(team=team, session_number=session_number, mode="mesa",
                           outcomes=outcomes, ideas_generated=len(outcomes),
                           duplicates_dropped=ctx.n_duplicadas, off_universe_dropped=ctx.n_fuera_universo,
                           format_failures=int(lider.informe is None), config_sha=sha)
    informe = lider.informe
    declarados = {e.strategy_id for e in informe.envios} if informe else set()
    reales = {o.strategy_id for o in outcomes}
    incoherencias = len(declarados - reales) + len(reales - declarados) if informe else 0
    n_revisiones = sum(1 for e in informe.envios if e.revisada) if informe else 0
    n_descartadas = len(informe.descartadas_antes_del_laboratorio) if informe else 0

    # El mismo cierre que el control, línea a línea (decisions/0149). El
    # sidecar va a `experiment_dir` aunque no haya store: los tests de la mesa
    # corren sin base y el sidecar sigue siendo la verdad del cierre.
    cerrar_memoria(outcomes, memory, clients, session_number, modo_memoria, store, log,
                   terreno=terreno_texto, experiment_dir=experiment_dir,
                   reglas_candidatas=reglas_candidatas_de(informe))

    if (PORTFOLIO_CADA_N_SESIONES and session_number % PORTFOLIO_CADA_N_SESIONES == 0
            and len(memory.active_strategies) >= PORTFOLIO_MIN_ESTRATEGIAS and store):
        try:
            rehacer_portfolio(memory, store, log)
        except Exception as exc:  # noqa: BLE001
            log.error("portfolio: %s: %s — la sesión sigue", type(exc).__name__, str(exc)[:120])

    memory.total_sessions += 1
    memory.total_ideas_generated += result.ideas_generated
    memory.total_approved += len(result.approved)
    memory.total_vetoed = len(memory.vetoed_strategies)

    log.info("MESA sesión %d: %d envíos, %d aprobadas, término %s, %d incoherencias",
             session_number, len(outcomes), len(result.approved), lider.termino, incoherencias)
    perdidas = result.dropped_at(DROPPED_AT_ERROR)
    if perdidas:
        log.error("  %d envíos PERDIDOS por errores no controlados", perdidas)
    try:
        metricas = medir(ctx, informe, lider.transcript)
    except Exception as exc:  # noqa: BLE001 — medir no puede tirar la sesión
        log.error("métricas de la mesa: %s: %s", type(exc).__name__, str(exc)[:120])
        metricas = None
    return ResultadoMesa(result, informe, lider, ctx.envios_usados, n_revisiones, n_descartadas,
                         incoherencias, lider.session_id, metricas=metricas)
