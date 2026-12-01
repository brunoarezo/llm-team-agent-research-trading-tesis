"""Ejecución de una sesión completa: encadena los ocho roles.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §1 y
decisions/0025 (runner propio en lugar de LangGraph).

EL FLUJO
    Orchestrator → Researcher → [por cada idea: Coder → Optimizer → gates
    → Evaluator ∥ Challenger → Risk Manager] → Portfolio Creator

    El Evaluator y el Challenger reciben el MISMO ValidationReport, calculado
    una sola vez antes de ambos. Que no haya dependencia entre ellos es lo que
    preserva la independencia adversarial (decisions/0009 y 0023).

LO QUE SE ABANDONA POR EL CAMINO NO ES UN FALLO
    Una idea puede caerse en cualquier punto: el Coder no consigue código
    válido, el Optimizer no encuentra meseta, los gates vetan. Cada caída se
    registra con su motivo. La proporción de cada motivo por equipo es un dato
    del análisis, no ruido operativo.

VERIFICACIÓN DE ESCRITURAS EN LAS ARISTAS
    Tras cada rol que escribe se comprueba contra disco que escribió lo que
    dijo (decisions/0008). Se hace aquí y no en un prompt porque el agente que
    alucina la escritura también alucinaría la verificación.
"""

from __future__ import annotations

import math
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

from team_agent.agents.challenger import run_challenger, run_challenger_ronda2
from team_agent.agents.code_contract import compile_strategy
from team_agent.agents.coder import CoderResult, LLMClient, run_coder
from team_agent.agents.evaluator import run_evaluator, run_evaluator_ronda2
from team_agent.agents.optimizer import run_optimizer
from team_agent.agents.aprendiz import casos_desde, run_aprendiz
from team_agent.agents.mejorador import diagnosticos_desde, run_mejorador
from team_agent.agents.orchestrator import run_orchestrator
from team_agent.agents.portfolio_creator import run_portfolio_creator
from team_agent.agents.researcher import run_researcher, signature
from team_agent.agents.asignador import sortear
from team_agent.agents.terreno import cobertura_por_ambito, terreno_de_la_sesion
# Las dos mitades del veto determinista llegan por separado, no como
# `deterministic_veto`: en `arbitrado` se aplican en momentos distintos —los
# gates antes del debate y el auto-veto sobre el veredicto final— y ese orden
# es justo lo que hace apelable al STRONG_REJECT (decisions/0095).
from team_agent.agents.risk_manager import (
    auto_veto_challenger, rastro_del_debate, run_risk_manager, veto_reasons)
from team_agent.agents.stop_liveness import revisar_stop
from team_agent.backtesting.engine import BacktestResult, run_backtest
from team_agent.backtesting.estres_ajuste import estres_de_ajuste, veto_de_ajuste
from team_agent.backtesting.sondas import (
    ContextoSonda, ResultadoSonda, correr_sonda, refuta)
from team_agent.backtesting.validation import ValidationInput, dsr_del_ajuste, run_validation
from team_agent.backtesting.walk_forward import Split, pnl_por_ventana
from team_agent.config.gates import WF_VENTANAS_AJUSTE


@dataclass(frozen=True)
class _Tramos:
    """Lo que `SessionStore` necesita de un split: los dos indices.

    Un par no tiene un `Split` unico —son dos instrumentos alineados— asi que
    se le pasa esta vista en lugar de cambiar la firma del store y con ella sus
    tests (decisions/0043).
    """

    in_sample: object
    out_of_sample: object
from team_agent.config.mercado_disponible import instrumentos_validos
from team_agent.data.sources import IDEAS_ANTERIORES_A
from team_agent.config.preregistration import config_sha
# Alias obligado: `config.memoria` ya exporta un `MODO_POR_DEFECTO` distinto y
# los dos ejes conviven en la firma de `run_session`.
from team_agent.config.debate import (
    MODO_POR_DEFECTO as MODO_DEBATE_POR_DEFECTO, ModoDebate,
    hay_segunda_ronda, validar as validar_modo_debate)
from team_agent.config.memoria import (
    MODO_POR_DEFECTO, ModoMemoria, aprende, desalojo_por_cobertura,
    mejorador_ve_memoria, ve_terreno)
# Mismo alias obligado que en `debate`: `config.stops` exporta su propio
# `MODO_POR_DEFECTO` y los tres ejes conviven en la firma de `run_session`.
from team_agent.config.stops import (
    MODO_POR_DEFECTO as MODO_STOP_POR_DEFECTO, ModoStop, pide_stop,
    stop_opcional as es_stop_opcional,
    validar as validar_modo_stop)
from team_agent.config.settings import (
    MAX_IDEAS_EN_PARALELO, MEJORAR_TRAS_N_CAIDAS, N_IDEAS_MEJORADAS,
    N_REGLAS_POR_SESION, OPTIMIZER_CONFIG, PORTFOLIO_CADA_N_SESIONES,
    PORTFOLIO_MIN_ESTRATEGIAS, VENTANA_COBERTURA)
from team_agent.backtesting.engine import run_pair_backtest
from team_agent.data.provider import (
    SplitProvider, es_par, instrumento_de, par_de)
from team_agent.llm.client import SinSaldo
from team_agent.logging_setup import get_logger
from team_agent.persistence.session_io import SessionStore
from team_agent.persistence.team_memory_io import guardar_cierre_memoria
from team_agent.schemas.evaluation import (
    ChallengerOutput, EvaluatorOutput, ObjecionFalsable, ValidationReport)
from team_agent.schemas.memory import ApprovedStrategy, TeamMemory, VetoRecord
from team_agent.schemas.orchestrator import OrchestratorInput
from team_agent.schemas.strategy import OptimizerOutput, StrategyIdea

# Motivos por los que una idea puede no llegar al final. Se cuentan por equipo.
DROPPED_AT_CODER = "coder"
DROPPED_AT_OPTIMIZER = "optimizer"
DROPPED_AT_GATES = "gates"
# Una idea perdida por un fallo de infraestructura —un 429, un corte de red— no
# es un fallo del modelo y **no puede contarse como tal**: los motivos de caída
# son la variable con la que se comparan los equipos (decisions/0047).
DROPPED_AT_ERROR = "error"

# Quién decide la celda de cada idea (H3, decisions/0185).
ASIGNADORES = ("ninguno", "thompson")

log = get_logger("session")


@dataclass
class StrategyOutcome:
    """Qué pasó con una idea concreta."""

    idea: StrategyIdea
    strategy_id: str
    approved: bool = False
    dropped_at: str | None = None
    reason: str | None = None
    n_trades_is: int = 0
    n_trades_oos: int = 0
    # Siempre el veredicto FINAL: en `una_pasada` es el unico que hay; en
    # `arbitrado`, el de la ronda 2 si la hubo. Las 49 sesiones ya corridas
    # guardaron este significado y cambiarlo reescribiria su analisis en
    # silencio (decisions/0095).
    challenger_verdict: str | None = None
    # El de la ronda 1, aparte. La tasa de desacuerdo con el Evaluator de
    # decisions/0023 se mide sobre el, y sin los dos veredictos no hay tasa de
    # retractacion.
    challenger_verdict_r1: str | None = None
    risk_manager_consulted: bool = False
    # Igual que el veto: la aprobada viaja con el resultado y se anota al
    # final, en orden de idea (decisions/0046).
    approved_record: ApprovedStrategy | None = None
    # El veto viaja con el resultado en lugar de escribirse en la memoria
    # desde dentro: con las ideas en paralelo, el orden de escritura
    # dependeria de que hilo termina primero, y la memoria del equipo
    # alimenta la sesion siguiente, asi que dejaria de ser reproducible.
    veto_record: VetoRecord | None = None
    # Lo que se sabe de la idea SIN mirar el tramo de evaluación. Viaja en el
    # outcome y no se vuelve a leer de la base: el Mejorador, el Aprendiz y la
    # mesa lo consumen por esta única vía (decisions/0144). Antes no existían y
    # los tres consumidores, que los pedían con `getattr`, veían siempre
    # "no disponible".
    sharpe_ajuste: float | None = None
    ancho_meseta: float | None = None
    parametros: dict | None = None
    # Las dos del gate de costes in-sample (decisions/0143), que las rellena
    # `_process_idea` justo antes de decidir si evalúa.
    sharpe_ajuste_costes_x2: float | None = None
    ratio_coste_expectancy: float | None = None
    # El DSR del tramo de ajuste: el mismo número que juzga el gate, calculado
    # con `dsr_del_ajuste` en cuanto hay backtest in-sample, así que también lo
    # llevan las que caen por costes antes de evaluar (decisions/0163).
    dsr_ajuste: float | None = None


@dataclass
class SessionResult:
    team: str
    session_number: int
    mode: str
    outcomes: list[StrategyOutcome] = field(default_factory=list)
    ideas_generated: int = 0
    duplicates_dropped: int = 0
    off_universe_dropped: int = 0
    # Cuantas de las ideas procesadas vinieron del rol de mejora. Se cuenta
    # aparte porque su tasa de aprobacion frente a las de cero es justo lo que
    # dice si el rol aporta (decisions/0050).
    ideas_mejoradas: int = 0
    similar_to_vetoed: int = 0
    web_ratio: float = 0.0
    format_failures: int = 0
    config_sha: str = ""
    # H3 (decisions/0185): las celdas sorteadas por el asignador, las ideas que el
    # investigador propuso fuera de su celda y las celdas que quedaron sin cubrir.
    celdas_asignadas: list = field(default_factory=list)
    fuera_de_celda: int = 0
    celdas_sin_cubrir: list = field(default_factory=list)

    @property
    def approved(self) -> list[StrategyOutcome]:
        return [o for o in self.outcomes if o.approved]

    @property
    def approval_rate(self) -> float:
        return len(self.approved) / self.ideas_generated if self.ideas_generated else 0.0

    def dropped_at(self, stage: str) -> int:
        return sum(1 for o in self.outcomes if o.dropped_at == stage)


@dataclass
class TeamClients:
    """Un cliente por rol. En los equipos homogéneos son el mismo objeto; en
    Team Mix, distintos (config/teams.py)."""

    orchestrator: LLMClient
    researcher: LLMClient
    coder: LLMClient
    evaluator: LLMClient
    challenger: LLMClient
    risk_manager: LLMClient
    # Opcional: sin el, la sesion no hace la segunda oleada de mejora.
    mejorador: LLMClient | None = None
    # Opcional: sin el, la sesion no generaliza sus fracasos en reglas.
    aprendiz: LLMClient | None = None


@dataclass
class ResultadoDebate:
    """Lo que produjo el trío, con el rastro de la segunda ronda si la hubo.

    Los nombres de los campos son la interfaz con la persistencia:
    `save_validation_report` los lee por atributo, sin importar este tipo. Un
    renombre aquí no rompería nada — dejaría de escribirse en silencio y el
    brazo correría sin los datos que lo justifican.
    """

    challenger_final: ChallengerOutput | None
    evaluator_final: EvaluatorOutput
    verdict_r1: str | None = None
    objecion: ObjecionFalsable | None = None
    resultado_sonda: ResultadoSonda | None = None
    refutada: bool | None = None
    rastro: str | None = None
    # ¿Llegó la ronda 2 a emitir un veredicto propio?
    #
    #   None   — no hubo ronda 2 que dictaminar (`una_pasada`, sin objeción
    #            falsable, o estrategia de par).
    #   False  — se intentó y NO dictaminó: reventó o falló el formato.
    #   True   — dictaminó.
    #
    # Va a la columna `ronda2_dictamino` como NULL / 0 / 1. Sin este campo el
    # False y el True son la MISMA fila: en los dos casos
    # `challenger_final` es un `ChallengerOutput` con veredicto, y cuando la
    # ronda 2 no dictaminó ese veredicto es el de la ronda 1. Es decir, "el
    # adversario sostuvo su objeción pese a que su propia prueba la refutó"
    # —el resultado que este brazo existe para medir— sería indistinguible de
    # "la ronda 2 se cayó". La tasa de retractación de decisions/0095 se
    # inflaría con ruido de infraestructura sin dejar rastro.
    ronda2_dictamino: bool | None = None


def ejecutar_debate(
    optimizer_output: OptimizerOutput,
    report: ValidationReport,
    backtest: BacktestResult,
    memory: TeamMemory,
    challenger: ChallengerOutput | None,
    verdict_r1: str | None,
    ctx_sonda: ContextoSonda | None,
    clients: TeamClients,
    modo_debate: ModoDebate,
    prefijo: str = "",
) -> ResultadoDebate:
    """El Evaluator de la ronda 1 y, si corresponde, la segunda ronda entera.

    Recibe el Challenger de la ronda 1 ya dictaminado: quien llama lo necesita
    antes para poder correr los gates puros, y los gates deciden antes que
    cualquier modelo (decisions/0095).

    Hay segunda ronda solo si el modo la pide, si el Challenger supo proponer
    una prueba que resolviera su duda, y si la estrategia admite sonda.
    `ctx_sonda` es `None` para las de par: las sondas son de un solo
    instrumento, así que una objeción sobre un par no se puede arbitrar. Ese
    caso **sí registra la objeción**: el Challenger supo decir qué lo
    refutaría, y lo que faltó fue el contexto para medirlo. Lo que dice que no
    se arbitró es `ronda2_dictamino IS NULL`, no la ausencia de objeción.

    De esa distinción vive la tasa de falsabilidad de decisions/0095: cerca de
    un tercio de los informes son de par, y dejarlos sin objeción los contaría
    como «el modelo no supo proponer prueba», que es lo contrario de lo que
    pasó. `objecion_sonda IS NULL` queda reservado para eso, que es el dato
    sobre el rol.

    `prefijo` es el `[n/total]` de la idea. Las ideas corren en paralelo, asi
    que una linea de log sin el no se puede atribuir a ninguna.
    """
    evaluator_r1 = run_evaluator(
        optimizer_output, backtest, report, memory, clients.evaluator)

    objecion = challenger.objecion if challenger else None
    if not (hay_segunda_ronda(modo_debate) and objecion and ctx_sonda):
        # La objeción viaja igual: es un dato sobre el rol adversarial, y
        # existió aunque no se haya podido arbitrar. `resultado_sonda`,
        # `refutada` y `ronda2_dictamino` se quedan en `None`, que es lo que
        # dice que no hubo ronda 2.
        return ResultadoDebate(challenger, evaluator_r1, verdict_r1, objecion)

    # NADA DE LA SEGUNDA RONDA PUEDE TIRAR LA IDEA
    #     Si la sonda o una de las dos llamadas revienta, `_process_idea` la
    #     trataría como fallo de infraestructura y perdería un juicio de ronda
    #     1 que `una_pasada` habría completado. Eso sería una diferencia de
    #     tasa de caída ENTRE BRAZOS que no viene del debate sino de tener más
    #     código corriendo, y contamina justo la comparación que 0095 quiere
    #     medir. Es la misma regla que el fallo de formato ya tenía: se
    #     degrada al dictamen de la ronda 1, se registra y se sigue.
    #
    #     LA EXCEPCIÓN ES `SinSaldo`, que sí sale: no es un fallo de esta
    #     ronda sino de la cuenta, y ninguna llamada posterior va a funcionar
    #     (decisions/0051). Ver la guarda de abajo.
    resultado: ResultadoSonda | None = None
    refutada: bool | None = None
    # Los DOS modos de fallo de la ronda 2 —que reviente y que no consiga el
    # formato— tienen que dejar esto igual: en ambos no hubo segundo dictamen.
    ronda2_dictamino = False
    challenger_final, evaluator_final = challenger, evaluator_r1
    # QUÉ ETAPA REVENTÓ, PORQUE NO DAN LO MISMO
    #     Si cae la sonda o la ronda 2 del Challenger, las dos mitades del
    #     debate se quedan en la ronda 1 y la fila es coherente. Pero si cae
    #     `run_evaluator_ronda2` DESPUÉS de que el Challenger ya dictaminó, el
    #     Risk Manager recibe una narrativa de ronda 1 frente a un veredicto de
    #     ronda 2, y `ronda2_dictamino` dice `True` sin que haya columna que
    #     cuente la asimetría del lado del Evaluator. No se puede deducir de la
    #     base, así que como mínimo tiene que quedar dicho en el log.
    etapa = "sonda"
    try:
        resultado = correr_sonda(objecion.sonda, objecion.parametro, ctx_sonda)
        # `refuta` devuelve `None` exactamente cuando no se pudo medir. Se
        # calcula aquí y solo aquí: los prompts de la ronda 2 dependen de que
        # `refutada is not None` implique que hay un valor que enseñar.
        refutada = refuta(resultado, objecion.umbral, objecion.direccion)
        log.info("%s sonda %s: valor=%s, refuta=%s",
                 prefijo, objecion.sonda, resultado.valor, refutada)

        etapa = "challenger ronda 2"
        r2 = run_challenger_ronda2(optimizer_output, report, objecion,
                                   resultado, refutada, clients.challenger)
        # Si el formato falla, vale el veredicto de la ronda 1: el silencio del
        # modelo no es un permiso (decisions/0022). Pero que valga NO es que
        # se haya dictado: se anota aparte para que la fila lo diga.
        challenger_final = r2.value or challenger
        ronda2_dictamino = r2.value is not None

        etapa = "evaluator ronda 2"
        evaluator_final = run_evaluator_ronda2(
            optimizer_output, backtest, report, memory, objecion, resultado,
            clients.evaluator)
    except SinSaldo:
        # Sin saldo NO se absorbe, ni siquiera aquí: ninguna llamada posterior
        # va a funcionar (decisions/0051). Tragárselo no solo produciría veinte
        # fallos idénticos: cuando los gates puros ya vetaron, `run_risk_manager`
        # decide sin tocar el modelo y no lo volvería a lanzar, así que la
        # sesión seguiría entera escribiendo filas de un debate que nunca
        # ocurrió.
        raise
    except Exception as fallo:
        # Se registra con la etapa y el tipo: una segunda ronda que revienta
        # seguido es un dato sobre el brazo, y sin la traza no se distinguiría
        # de una idea que simplemente no llegó a debatirse.
        log.warning("%s la segunda ronda no se pudo completar en la etapa «%s» "
                    "(%s: %s): vale el dictamen de la ronda 1",
                    prefijo, etapa, type(fallo).__name__, fallo)
        if etapa == "evaluator ronda 2" and ronda2_dictamino:
            # El caso torcido, y el único que no se lee en la base: el
            # Challenger ya dictaminó y el Evaluator no, así que el Risk
            # Manager va a pesar una narrativa de ronda 1 contra un veredicto
            # de ronda 2 mientras `ronda2_dictamino` dice `True`. Se dice
            # aparte para que sea recuperable desde el log.
            log.warning("%s el Challenger SÍ dictaminó en la ronda 2 y el "
                        "Evaluator no: la narrativa que verá el Risk Manager "
                        "es la de la ronda 1", prefijo)

    # `verdict_r1` no puede faltar aquí: la objeción sale del
    # `ChallengerOutput` de la ronda 1, así que haber llegado hasta este punto
    # ya implica que hubo dictamen. Pasarlo con un `or "-"` fingiría una rama
    # que no puede darse.
    #
    # `verdict_r2` es otra cosa. Si la ronda 2 no dictaminó, `challenger_final`
    # ES el objeto de la ronda 1 y su veredicto sería idéntico a `verdict_r1`:
    # pasarlo diría "sostuvo su objeción" sobre un modelo que no llegó a
    # hablar, y con `refutada` medida de verdad eso se narra al Risk Manager
    # como «no honró lo que había declarado de antemano». Se pasa `None`, que
    # cae fuera del `Literal` y dispara la rama que `rastro_del_debate` tiene
    # para exactamente este estado.
    #
    # Sin sonda no hay rastro que contar: `rastro_del_debate` describe qué hizo
    # el Challenger frente al número, y sin número no hubo tal cosa.
    return ResultadoDebate(
        challenger_final, evaluator_final, verdict_r1, objecion, resultado,
        refutada,
        rastro_del_debate(
            objecion, resultado, refutada, verdict_r1,
            challenger_final.overall_verdict if ronda2_dictamino else None)
        if resultado is not None else None,
        ronda2_dictamino,
    )


def _finito(x: float | None) -> float | None:
    """`None` para lo que no es un número finito.

    Un `nan` o un `inf` en el outcome llegaría como "nan" al prompt del
    Mejorador, del Aprendiz o de la mesa, en vez de "no disponible".
    """
    if x is None:
        return None
    try:
        return float(x) if math.isfinite(x) else None
    except TypeError:
        return None


def _process_idea(
    idea: StrategyIdea,
    datos: SplitProvider,
    clients: TeamClients,
    memory: TeamMemory,
    session_number: int,
    store: SessionStore | None = None,
    n: int = 1,
    total: int = 1,
    market_regime: str | None = None,
    # Para re-juzgar una estrategia ya escrita, cuando un defecto nuestro le
    # negó el juicio que le tocaba (decisions/0055). El id se reutiliza porque
    # de él sale la semilla del optimizador: con uno nuevo saldrían otros
    # parámetros y ya no sería la misma estrategia.
    codigo_existente: str | None = None,
    strategy_id_fijo: str | None = None,
    modo_debate: ModoDebate = MODO_DEBATE_POR_DEFECTO,
    modo_stop: ModoStop = MODO_STOP_POR_DEFECTO,
) -> StrategyOutcome:
    """Lleva una idea desde el código hasta la decisión, o la abandona antes.

    Los datos son los del instrumento que **la idea declara**, no los de la
    sesión: antes una tesis sobre futuros del VIX se evaluaba sobre oro y las
    cifras resultantes no describían nada (decisions/0036).
    """
    par = es_par(idea)
    if par:
        (symbol, symbol_b, timeframe), (is_a, is_b), (oos_a, oos_b) = par_de(idea, datos)
        etiqueta = f"{symbol}-{symbol_b}"
    else:
        symbol, timeframe = instrumento_de(idea, datos)
        split = datos.get(symbol, timeframe)
        symbol_b = None
        is_a, oos_a = split.in_sample, split.out_of_sample
        is_b = oos_b = None
        etiqueta = symbol
    strategy_id = strategy_id_fijo or (
        f"{idea.type[:4].upper()}_{etiqueta}_{timeframe}_{uuid.uuid4().hex[:8]}")
    outcome = StrategyOutcome(idea=idea, strategy_id=strategy_id)
    inicio = time.monotonic()
    # Con varias ideas a la vez las trazas se entrelazan: sin el prefijo no se
    # sabe de cual es cada linea.
    p = f"[{n}/{total}]"
    log.info("%s idea '%s' (%s) sobre %s %s%s",
             p, idea.name[:44], idea.type, etiqueta.upper(), timeframe,
             " [par]" if par else "")

    # Los pares no llevan stop en esta versión: un stop sobre un spread de dos
    # patas necesita definir si se mide sobre el spread o sobre cada pata, y es
    # un diseño propio (decisions/0117).
    exige_stop = pide_stop(modo_stop) and not par

    if codigo_existente is not None:
        log.info("%s codigo ya escrito: se salta el coder", p)
        coded = CoderResult(idea=idea, source=codigo_existente, param_space=None)
    else:
        log.info("%s coder...", p)
        coded = run_coder(idea, clients.coder, is_a.tail(3000),
                          trace=lambda m: log.info("%s   %s", p, m),
                          ohlcv_b=is_b.tail(3000) if par else None,
                          exige_stop=exige_stop)
    if not coded.ok:
        outcome.dropped_at, outcome.reason = DROPPED_AT_CODER, coded.failure_reason
        log.info("%s CAE en coder tras %d intentos: %s",
                 p, len(coded.attempts), (coded.failure_reason or "")[:90])
        if store and coded.attempts:
            ruta = store.record_code(strategy_id, coded.attempts[-1].source, valid=False)
            store.record_outcome(outcome, idea, ruta, None, None)
        return outcome
    log.info("%s codigo valido en %d intento(s)", p, len(coded.attempts))
    code_file = store.record_code(strategy_id, coded.source, valid=True) if store else ""

    module = compile_strategy(coded.source, es_par=par, exige_stop=exige_stop)
    # `declarado_opcional` (decisions/0119): el optimizador solo puede elegir
    # no usar el stop cuando el contrato lo exigió en primer lugar. Sin
    # `exige_stop` no hay `stop_space`, así que la pregunta ni se plantea.
    opcional = exige_stop and es_stop_opcional(modo_stop)
    log.info("%s optimizer (%d ensayos)...", p, OPTIMIZER_CONFIG["n_trials"])
    opt = run_optimizer(
        module.generate_signals, module.param_space, is_a,
        symbol, timeframe, strategy_id,
        ohlcv_b=is_b, symbol_b=symbol_b,
        stop_space=module.stop_space if exige_stop else None,
        stop_opcional=opcional,
    )
    # ANTES del rechazo por meseta, no después: cuando el optimizador tumba la
    # idea por borde o por entorno frágil es justo cuando el Mejorador necesita
    # saber dónde estaba el candidato. `opt.best_params` es `None` en ese caso y
    # el candidato vive en la sonda (`NeighbourhoodProbe.candidate`).
    outcome.ancho_meseta = _finito(opt.plateau_width)
    outcome.parametros = opt.best_params or (opt.probe.candidate if opt.probe else None)
    if not opt.found_plateau:
        outcome.dropped_at, outcome.reason = DROPPED_AT_OPTIMIZER, opt.rejection_reason
        log.info("%s CAE en optimizer: %s", p, opt.rejection_reason)
        if store:
            store.record_outcome(outcome, idea, code_file, module.param_space, None)
        return outcome
    log.info("%s optimizer: meseta=%.0f%%, vecinos %d/%d, params=%s",
             p, opt.plateau_width * 100, opt.probe.n_ok, len(opt.probe.metrics),
             opt.best_params)

    if par:
        sen_is = module.generate_signals(is_a, is_b, **opt.best_params)
        sen_oos = module.generate_signals(oos_a, oos_b, **opt.best_params)
        bt_is = run_pair_backtest(is_a, is_b, *sen_is, symbol, symbol_b, timeframe)
        bt_oos = run_pair_backtest(oos_a, oos_b, *sen_oos, symbol, symbol_b, timeframe)
        # Para los gates, "estar dentro" es tener el spread abierto en
        # cualquiera de las dos direcciones.
        e_is, x_is = sen_is[0] | sen_is[2], sen_is[1] | sen_is[3]
        e_oos, x_oos = sen_oos[0] | sen_oos[2], sen_oos[1] | sen_oos[3]
    else:
        e_is, x_is = module.generate_signals(is_a, **opt.best_params)
        e_oos, x_oos = module.generate_signals(oos_a, **opt.best_params)
        bt_is = run_backtest(is_a, e_is, x_is, symbol, timeframe,
                             stop_atr=opt.best_stop_atr)
        bt_oos = run_backtest(oos_a, e_oos, x_oos, symbol, timeframe,
                              stop_atr=opt.best_stop_atr)
    outcome.n_trades_is, outcome.n_trades_oos = bt_is.n_trades, bt_oos.n_trades
    # Solo el del tramo de AJUSTE. Sin operaciones el Sharpe de VectorBT es
    # `nan`, que en el prompt saldría como "nan" en vez de "no disponible".
    outcome.sharpe_ajuste = _finito(bt_is.sharpe_ratio) if bt_is.n_trades else None
    if bt_is.n_trades:
        dsr = dsr_del_ajuste(bt_is.portfolio.returns(), opt.n_trials, opt.trials,
                             "metric", timeframe)
        outcome.dsr_ajuste = _finito(dsr.deflated) if dsr else None
    log.info("%s backtest: %d ops IS / %d ops OOS | Sharpe OOS=%.2f",
             p, bt_is.n_trades, bt_oos.n_trades, bt_oos.sharpe_ratio)
    if store:
        store.record_backtests(strategy_id, _Tramos(is_a, oos_a),
                               bt_is, bt_oos, opt.best_params)
        if exige_stop:
            # Para TODA estrategia que llega a backtest en un brazo con stop,
            # aprobada o no: `opt.best_stop_atr` puede ser `None` en
            # `declarado_opcional` cuando el optimizador eligió no usarlo, y
            # esa elección es justo el dato que este sidecar existe para
            # registrar (decisions/0119). No entra en `best_params` ni en el
            # esquema -- ver el porqué en `guardar_stop`.
            store.record_stop(strategy_id, opt.best_stop_atr)

    if opt.best_stop_atr is not None:
        # El stop declarado tiene que haberse disparado alguna vez, o
        # entraría al análisis "con stop" sin tener protección real
        # (decisions/0117). Se comprueba sobre el in-sample, antes de gastar
        # los gates y el debate en una estrategia que ya se sabe descartable.
        problema = revisar_stop(bt_is, opt.best_stop_atr)
        if problema:
            outcome.dropped_at, outcome.reason = DROPPED_AT_OPTIMIZER, problema
            log.info("%s CAE por stop inerte: %s", p, problema)
            if store:
                # A diferencia del rechazo por meseta (donde `best_params` es
                # `None` porque no hubo candidato), acá el optimizador SÍ
                # encontró meseta: `opt.best_params` es el diccionario real con
                # el que ya se corrieron `bt_is`/`bt_oos` y que
                # `record_backtests` ya persistió arriba. Guardar `None` acá
                # dejaría la fila del outcome sin los parámetros que la tabla
                # de backtests sí tiene, perdiendo justo el dato que este
                # brazo existe para producir: qué combinación de parámetros
                # da un stop que nunca se dispara.
                store.record_outcome(outcome, idea, code_file, module.param_space,
                                     opt.best_params)
            return outcome

    # El mismo estrés de costes del gate 2, pero sobre el tramo de AJUSTE
    # (decisions/0143). Corre DESPUÉS de `bt_oos`, que ya se persistió arriba:
    # el invariante no es de orden sino de datos -- el motivo y las cifras de
    # este gate salen solo del tramo de ajuste, y ningún consumidor lee
    # `bt_oos` de una idea vetada aquí. Mismos parámetros que eligió el
    # optimizador: no es una búsqueda más, así que no añade ensayos al
    # Deflated Sharpe. Si ni el Sharpe del tramo sobre el que se seleccionó
    # aguanta el doble de costes, no hay edge que evaluar -- y lo que se ahorra
    # son los backtests de validación a 1x/1.5x/2x, el monkey test y las
    # llamadas a Challenger, Evaluator y Risk Manager (no el backtest base de
    # evaluación). El par va sin stop, igual que su `bt_is`:
    # `run_pair_backtest` no lo admite (decisions/0117).
    bt_is_x2 = (
        run_pair_backtest(is_a, is_b, *sen_is, symbol, symbol_b, timeframe,
                          cost_multiplier=2.0)
        if par else
        run_backtest(is_a, e_is, x_is, symbol, timeframe, cost_multiplier=2.0,
                     stop_atr=opt.best_stop_atr)
    )
    estres = estres_de_ajuste(bt_is, bt_is_x2, symbol, symbol_b)
    outcome.sharpe_ajuste_costes_x2 = estres.sharpe_costes_x2
    outcome.ratio_coste_expectancy = estres.ratio_coste_expectancy
    if store:
        store.record_estres_ajuste(strategy_id, estres)

    problema = veto_de_ajuste(estres)
    if problema:
        outcome.dropped_at, outcome.reason = DROPPED_AT_GATES, problema
        # No se consultó a ningún modelo: la cifra que mide cuántos vetos
        # decidieron los gates solos tiene que contar también estos.
        outcome.risk_manager_consulted = False
        outcome.veto_record = VetoRecord(
            id=strategy_id, strategy_name=idea.name, strategy_type=idea.type,
            idea_signature=signature(idea),
            # Lo mismo que devuelve `risk_manager.build_scope`, escrito a mano:
            # esa función recibe un `OptimizerOutput`, que aquí todavía no
            # existe (se arma después de `run_validation`).
            scope={"strategy_type": idea.type, "symbol": symbol,
                   "timeframe": timeframe},
            veto_reason=problema, veto_date=date.today(),
            challenger_verdict=None, auto_veto_triggered=True,
            session_number=session_number,
        )
        log.info("%s CAE por costes en el ajuste (%.0fs): %s",
                 p, time.monotonic() - inicio, problema[:90])
        if store:
            # Sin fila en `validation_reports`: no hubo informe de validación,
            # igual que cuando cae por stop inerte.
            store.record_outcome(outcome, idea, code_file, module.param_space,
                                 opt.best_params, outcome.veto_record.scope)
        return outcome

    log.info("%s gates...", p)

    report = run_validation(ValidationInput(
        ohlcv=oos_a, entries=e_oos, exits=x_oos,
        symbol=symbol, timeframe=timeframe,
        signal_fn=module.indicators, params=opt.best_params,
        trials=opt.trials, param_cols=list(module.param_space),
        monkey_seed=opt.seed, n_optimizer_trials=opt.n_trials,
        # Del tramo de ajuste, no de este: es donde se seleccionó
        # entre los 25 ensayos (decisions/0052).
        retornos_ajuste=bt_is.portfolio.returns() if bt_is.n_trades else None,
        # Las sub-ventanas del walk-forward se recortan DENTRO del tramo de
        # ajuste (decisions/0006). Este campo existía desde el principio y
        # nadie lo rellenaba: el gate 4 nunca llegó a calcularse. Sigue sin
        # vetar (decisions/0013): es una métrica del informe. Pero una vez
        # relleno el Challenger SÍ lo lee (challenger.py, bloque DECAY y
        # DEPENDENCIA DE RÉGIMEN), así que su veredicto puede cambiar aunque
        # el gate en sí no vete.
        wf_window_pnls=(
            pnl_por_ventana(bt_is.portfolio.trades.records_readable,
                            WF_VENTANAS_AJUSTE)
            if bt_is.n_trades else None),
        ohlcv_b=oos_b, symbol_b=symbol_b,
        señales_par=sen_oos if par else None,
        # El mismo stop con el que se corrieron `bt_is`/`bt_oos`: los gates
        # tienen que juzgar la estrategia que después mide `analizar_stop.py`,
        # no su versión sin protección (decisions/0117).
        stop_atr=opt.best_stop_atr,
    ))

    optimizer_output = OptimizerOutput(
        strategy_idea=idea, code=coded.source, best_params=opt.best_params,
        insample_sharpe=bt_is.sharpe_ratio, outsample_sharpe=bt_oos.sharpe_ratio,
        n_trials_run=opt.n_trials, overfitting_flag=False,
    )

    # El Challenger corre ANTES del Evaluator y sin ver su narrativa: ambos
    # parten de la misma evidencia (decisions/0023).
    log.info("%s challenger...", p)
    challenger_result = run_challenger(optimizer_output, report,
                                       clients.challenger, modo_debate)
    challenger: ChallengerOutput | None = challenger_result.value
    outcome.challenger_verdict_r1 = challenger.overall_verdict if challenger else None
    log.info("%s challenger: %s", p, outcome.challenger_verdict_r1 or "sin dictamen")

    # Los gates PUROS deciden antes que el debate: si ya vetaron no hay nada
    # que debatir, y correr la sonda y las dos rondas 2 gastaria un backtest y
    # dos llamadas en una estrategia ya muerta (decisions/0095). El auto-veto
    # del Challenger NO va aqui: ver mas abajo.
    gates_puros = veto_reasons(report, timeframe, bt_is.n_trades, bt_oos.n_trades)

    log.info("%s evaluator...", p)
    if gates_puros:
        # La objecion se registra igual que en `ejecutar_debate`: los gates
        # mataron la estrategia, no la capacidad del Challenger de decir que
        # lo refutaria. Sin ella, la tasa de falsabilidad contaria estas filas
        # como "no supo proponer prueba".
        debate = ResultadoDebate(
            challenger,
            run_evaluator(optimizer_output, bt_oos, report, memory,
                          clients.evaluator),
            outcome.challenger_verdict_r1,
            challenger.objecion if challenger else None)
    else:
        # Las sondas son de un solo instrumento: un par no tiene contexto que
        # darles y se queda sin segunda ronda (limitacion declarada).
        ctx_sonda = None if par else ContextoSonda(
            ohlcv=oos_a, entries=e_oos, exits=x_oos, symbol=symbol,
            timeframe=timeframe, stop_atr=opt.best_stop_atr)
        debate = ejecutar_debate(optimizer_output, report, bt_oos, memory,
                                 challenger, outcome.challenger_verdict_r1,
                                 ctx_sonda, clients, modo_debate, p)

    challenger = debate.challenger_final
    evaluator_output = debate.evaluator_final
    outcome.challenger_verdict = (
        challenger.overall_verdict if challenger else None)

    # El auto-veto se aplica AHORA, sobre el veredicto final: asi, en
    # `arbitrado`, el STRONG_REJECT de la ronda 1 abre el debate en vez de
    # cerrarlo y la objecion tiene que sobrevivir a su propia prueba. En
    # `una_pasada` no hay ronda 2, el veredicto final es el de la ronda 1 y
    # esto es exactamente el `deterministic_veto` de siempre.
    gates_veto = gates_puros + auto_veto_challenger(challenger)
    outcome.risk_manager_consulted = not gates_veto
    if gates_veto:
        log.info("%s los gates deciden sin consultar al modelo (%d motivo(s))",
                 p, len(gates_veto))

    if store:
        store.record_validation(strategy_id, report, gates_veto,
                                outcome.challenger_verdict, outcome.risk_manager_consulted,
                                coded.retry_count, opt.seed,
                                modo_debate=modo_debate, debate=debate)

    decision = run_risk_manager(
        optimizer_output, evaluator_output, challenger, report,
        clients.risk_manager, symbol, timeframe, bt_is.n_trades, bt_oos.n_trades,
        rastro=debate.rastro,
    )

    if decision.decision == "VETO":
        outcome.dropped_at, outcome.reason = DROPPED_AT_GATES, decision.reason
        outcome.veto_record = VetoRecord(
            id=strategy_id, strategy_name=idea.name, strategy_type=idea.type,
            idea_signature=signature(idea),
            scope=decision.veto_scope or {},
            veto_reason=decision.reason, veto_date=date.today(),
            challenger_verdict=outcome.challenger_verdict,
            auto_veto_triggered=bool(gates_veto), session_number=session_number,
        )
        log.info("%s VETADA (%.0fs): %s", p, time.monotonic() - inicio, decision.reason[:90])
        if store:
            store.record_outcome(outcome, idea, code_file, module.param_space,
                                 opt.best_params, decision.veto_scope)
        return outcome

    outcome.approved = True
    outcome.approved_record = ApprovedStrategy(
        id=strategy_id, name=idea.name, source=idea.source, type=idea.type,
        idea_signature=signature(idea), symbol=etiqueta, timeframe=timeframe,
        code=coded.source, best_params=opt.best_params,
        insample_sharpe=bt_is.sharpe_ratio, outsample_sharpe=bt_oos.sharpe_ratio,
        sharpe_ratio=bt_oos.sharpe_ratio, sortino_ratio=bt_oos.sortino_ratio,
        max_drawdown=bt_oos.max_drawdown,
        n_trades_is=bt_is.n_trades, n_trades_oos=bt_oos.n_trades,
        approved_date=date.today(),
        regime_at_approval=market_regime,
        status="ACTIVE",
    )
    log.info("%s APROBADA (%.0fs)", p, time.monotonic() - inicio)
    if store:
        store.record_outcome(outcome, idea, code_file, module.param_space, opt.best_params)
    return outcome


def _rehacer_portfolio(memory, store, log) -> None:
    """Reparte el capital entre las aprobadas y guarda el resultado.

    Las series se llevan a barra horaria comun antes de alinearlas: las
    estrategias viven en timeframes distintos y una matriz de retornos mezclada
    no se puede correlacionar.
    """
    from datetime import date as _date

    from team_agent.backtesting.deflated_sharpe import PERIODS_PER_YEAR
    from team_agent.schemas.memory import PortfolioState

    series = store.retornos_de(
        [s.id for s in memory.active_strategies], fase="outsample")
    if len(series) < PORTFOLIO_MIN_ESTRATEGIAS:
        log.info("portfolio: solo %d series recuperables, hacen falta %d",
                 len(series), PORTFOLIO_MIN_ESTRATEGIAS)
        return

    horarias = {k: v.resample("1h").sum() for k, v in series.items()}
    r = run_portfolio_creator(horarias, periodos_por_ano=PERIODS_PER_YEAR["1h"])

    memory.active_portfolio = PortfolioState(
        active_strategies=[s for s in memory.active_strategies if s.id in r.pesos],
        weights=r.pesos, portfolio_sharpe=r.sharpe, portfolio_max_dd=r.max_drawdown,
        last_rebalance=_date.today(), n_active=r.n_estrategias)

    # Una fila por sesion: la memoria solo guarda la foto vigente.
    store.guardar_portfolio(r, n_vetoed=len(memory.vetoed_strategies))

    log.info("portfolio: %d estrategias | Sharpe %.2f | caida %.1f%% | "
             "correlacion media %+.3f | concentracion %.2f",
             r.n_estrategias, r.sharpe, r.max_drawdown * 100,
             r.correlacion_media, r.concentracion)
    for sid, w in sorted(r.pesos.items(), key=lambda kv: -kv[1])[:5]:
        log.info("    %5.1f%%  %s", w * 100, sid)
    for sid, motivo in r.excluidas.items():
        log.info("    fuera: %s (%s)", sid, motivo)


def anotar_en_memoria(outcomes, memory) -> None:
    """Anota vetos y aprobadas en la memoria, en el orden en que llegan.

    Compartido con la mesa autónoma (`mesa/sesion.py`), que produce sus
    outcomes por otro camino pero los anota igual (decisions/0126).
    """
    for o in outcomes:
        if o.veto_record is not None:
            memory.vetoed_strategies.append(o.veto_record)
        if o.approved_record is not None:
            memory.active_strategies.append(o.approved_record)


@dataclass
class CierreMemoria:
    """Qué hizo el cierre con la memoria normativa en una sesión.

    Va entero al sidecar `memory/v2/{team}_s{NNN}.json`: la tasa de admisión
    —hoy 45 admitidas contra 625 descartes— es la primera de las cuatro
    métricas con las que se mide si la v2 aprende (decisions/0149, 0152).
    """

    propuestas: list = field(default_factory=list)
    admitidas: list = field(default_factory=list)
    # (regla, "dormida" | "neta"): qué salió y por qué.
    desalojadas: list = field(default_factory=list)
    dormidas_vigentes: int = 0
    reglas_en_memoria: int = 0


def _cobertura_de(store, team: str, session_number: int):
    """`regla -> envíos en su ámbito durante la ventana`, o `None` sin base.

    Se calcula UNA vez por cierre, bajo el candado del store (la conexión es la
    que comparten los hilos de la sesión), y se resuelve en memoria para cada
    regla con `DesignRule.alcanza`, que es el mismo criterio de ámbito que usa
    el contraste.
    """
    conn = getattr(store, "conn", None)
    if conn is None:
        return None
    with store._lock:
        tabla = cobertura_por_ambito(conn, team,
                                     desde_sesion=session_number - VENTANA_COBERTURA)

    def cobertura(regla) -> int:
        return sum(n for (s, t), n in tabla.items() if regla.alcanza(s, t))
    return cobertura


def cerrar_memoria(outcomes, memory, clients, session_number, modo_memoria, store, log,
                   terreno: str | None = None, experiment_dir=None,
                   reglas_candidatas: list[dict] | None = None) -> CierreMemoria:
    """El cierre de memoria de una sesión, idéntico para el control y la mesa.

    Antes estaba escrito dos veces —aquí y en `mesa/sesion.py`— y las dos
    copias ya habían divergido: la de la mesa no registraba qué regla se
    descartaba. Un solo cierre es la condición para que "la misma memoria"
    signifique lo mismo en los dos brazos (decisions/0149).

    El orden importa y es fijo:
      1. anotar vetos y aprobadas, en orden de idea (decisions/0046);
      2. en `v2`, recontrastar `n_contradict` contra la base ya actualizada,
         para que el desalojo no decida con contadores de hace cien sesiones;
      3. generalizar los fracasos en reglas (si el brazo aprende);
      4. admitir cada regla: en `v2` con cobertura (siempre entra, sale
         primero la dormida); en el resto, el criterio de decisions/0077;
      5. dejar el sidecar.

    Un fallo del Aprendiz o del sidecar no tumba la sesión (decisions/0073).

    `reglas_candidatas` son hipótesis de regla del Forense de la mesa (Parte
    C). Llegan al Aprendiz como contexto y NUNCA entran solas: solo entra lo
    que el Aprendiz devuelve y pasa sus filtros (ámbito, respaldo). El
    control no las pasa.
    """
    cierre = CierreMemoria()
    anotar_en_memoria(outcomes, memory)

    team = getattr(store, "team", None) or memory.team_name
    terreno_visto = terreno if (terreno and ve_terreno(modo_memoria)) else None

    cobertura = None
    if desalojo_por_cobertura(modo_memoria):
        # Sin base no se puede declarar dormida a ninguna regla: todas cuentan
        # como vivas y el orden lo deciden la evidencia neta y la antigüedad.
        # Lo mismo si recontrastar o medir la cobertura revienta: se registra
        # y el cierre sigue (decisions/0073).
        try:
            memory.recontrastar()
            cobertura = _cobertura_de(store, team, session_number) or (lambda _r: 1)
        except Exception as exc:  # noqa: BLE001 — decisions/0073
            log.error("cierre de memoria: recontrastar/cobertura: %s: %s — todas las "
                      "reglas cuentan como vivas", type(exc).__name__, str(exc)[:120])
            cobertura = lambda _r: 1  # noqa: E731

    if clients.aprendiz and N_REGLAS_POR_SESION and aprende(modo_memoria):
        try:
            # `terreno` y `candidatas` solo se pasan si hay algo que pasar: los
            # dobles de test de `run_aprendiz` de los brazos v1 no conocen esos
            # parámetros, y sin ellos el prompt es byte a byte el de siempre.
            extra = {}
            if terreno_visto:
                extra["terreno"] = terreno_visto
            if reglas_candidatas:
                extra["candidatas"] = list(reglas_candidatas)
            reglas = run_aprendiz(casos_desde(outcomes), memory, clients.aprendiz,
                                  session_number, n_reglas=N_REGLAS_POR_SESION,
                                  trace=lambda m: log.info("  %s", m), **extra)
            for r in reglas:
                cierre.propuestas.append(r)
                desalojada = memory.add_design_rule(r, cobertura=cobertura)
                if desalojada is r:
                    log.info("  regla descartada, la memoria esta llena y tiene "
                             "menos respaldo: %s", r.pattern[:70])
                    continue
                cierre.admitidas.append(r)
                marca = " [REFUTADA por la propia base]" if r.refuted_by_own_base else ""
                log.info("  regla (respaldo %d)%s: %s", r.n_support, marca, r.pattern[:70])
                if desalojada is not None:
                    motivo = ("dormida" if cobertura is not None and cobertura(desalojada) == 0
                              else "neta")
                    cierre.desalojadas.append((desalojada, motivo))
                    log.info("    desaloja (%s): %s", motivo, desalojada.pattern[:60])
            log.info("reglas de diseno en memoria: %d", len(memory.design_rules))
        except Exception as exc:  # noqa: BLE001 — decisions/0073
            log.error("aprendiz: %s: %s — la sesion sigue",
                      type(exc).__name__, str(exc)[:120])

    if cobertura is not None:
        cierre.dormidas_vigentes = sum(1 for r in memory.design_rules if cobertura(r) == 0)
    cierre.reglas_en_memoria = len(memory.design_rules)

    carpeta = experiment_dir if experiment_dir is not None else getattr(store, "dir", None)
    if carpeta is not None:
        try:
            guardar_cierre_memoria(carpeta, team, session_number, cierre,
                                   modo_memoria=modo_memoria, terreno=terreno_visto)
        except Exception as exc:  # noqa: BLE001 — el sidecar es un registro, no el cierre
            log.error("cierre de memoria: no se pudo escribir el sidecar: %s: %s",
                      type(exc).__name__, str(exc)[:120])
    return cierre


def run_session(
    team: str,
    session_number: int,
    memory: TeamMemory,
    clients: TeamClients,
    datos: SplitProvider,
    n_ideas: int,
    market_regime: str | None = None,
    store: SessionStore | None = None,
    modo_memoria: ModoMemoria = MODO_POR_DEFECTO,
    modo_debate: ModoDebate = MODO_DEBATE_POR_DEFECTO,
    modo_stop: ModoStop = MODO_STOP_POR_DEFECTO,
    asignador: str = "ninguno",
) -> SessionResult:
    """Corre una sesión completa de un equipo sobre el universo.

    Cada idea se evalúa sobre el instrumento que ella misma declara; `datos` los
    entrega. Los splits ya traen el in-sample y el out-of-sample separados por
    el embargo, y **nada de lo que ocurre antes del Risk Manager toca el
    out-of-sample** salvo la evaluación final.
    """
    # Antes de nada: un modo inexistente o declarado-y-no-implementado no puede
    # llegar a correr. `replica` existe como nombre y no como código, así que
    # sin esta línea la sesión correría `una_pasada` y estamparía
    # `debate_mode='replica'` en cada fila — un brazo entero de datos que se
    # cree lo que no es (decisions/0095).
    validar_modo_debate(modo_debate)
    validar_modo_stop(modo_stop)
    sha = config_sha()
    # El mapa de terreno se calcula UNA vez, antes de que la sesión envíe nada
    # (decisions/0148). Lo reciben quienes proponen —Researcher, Aprendiz y,
    # en v2, el Mejorador—; el Orchestrator no, por paridad con la mesa. En
    # los brazos que no lo ven ni se consulta: `completa` queda byte a byte.
    mapa, terreno_texto = terreno_de_la_sesion(store, team, session_number, modo_memoria)
    # El asignador de H3 (decisions/0185) sortea la celda de cada idea con el mismo
    # mapa que ve el equipo. Sin mapa no corre: una sesión sin asignador anotada
    # como 'thompson' sería una de A1 dentro de A2.
    if asignador not in ASIGNADORES:
        raise ValueError(f"asignador {asignador!r}; válidos: {ASIGNADORES}")
    celdas = None
    if asignador == "thompson":
        if mapa is None:
            raise RuntimeError("asignador thompson sin mapa de terreno: la sesión no corre")
        celdas = sortear(mapa, n_ideas, f"{team}:{session_number}")
    t0 = time.monotonic()
    log.info("=" * 60)
    log.info("SESION %d | equipo %s | universo de %d instrumentos",
             session_number, team, len(instrumentos_validos()))
    log.info("=" * 60)

    log.info("orchestrator...")
    brief = run_orchestrator(
        OrchestratorInput(
            team_memory=memory, market_regime=market_regime,
            session_number=session_number,
            portfolio_sharpe_rolling=memory.active_portfolio.portfolio_sharpe or 0.0,
        ),
        clients.orchestrator,
    )

    # La firma se guardó al aprobar: no se puede reconstruir después porque la
    # estrategia no conserva sus condiciones en texto.
    evaluadas = {
        s.idea_signature for s in memory.active_strategies + memory.dormant_strategies
    } | {v.idea_signature for v in memory.vetoed_strategies if v.idea_signature}
    log.info("modo=%s | foco: %s", brief.mode, brief.focus_hint[:70])
    log.info("researcher (%d ideas)...", n_ideas)
    research = run_researcher(
        brief, memory, clients.researcher,
        # Anterior al tramo de EVALUACION, no al periodo entero: una idea
        # conocida en 2021 sigue siendo una prueba honesta sobre 2022-2026
        # (decisions/0065).
        before_date=IDEAS_ANTERIORES_A,
        evaluated_signatures=evaluadas, n_ideas=n_ideas,
        trace=lambda m: log.info("  %s", m),
        modo_memoria=modo_memoria,
        terreno=terreno_texto,
        celdas=celdas,
    )
    if celdas is not None:
        log.info("asignador: %d celdas; %d ideas fuera de su celda; %d sin cubrir",
                 len(celdas), getattr(research, "fuera_de_celda", 0),
                 len(getattr(research, "celdas_sin_cubrir", [])))

    result = SessionResult(
        team=team, session_number=session_number, mode=brief.mode,
        ideas_generated=len(research.ideas),
        duplicates_dropped=research.duplicates_dropped,
        off_universe_dropped=research.off_universe_dropped,
        similar_to_vetoed=research.similar_to_vetoed,
        web_ratio=research.web_ratio,
        format_failures=research.format_failures,
        config_sha=sha,
        celdas_asignadas=list(celdas or []),
        fuera_de_celda=getattr(research, "fuera_de_celda", 0),
        celdas_sin_cubrir=list(getattr(research, "celdas_sin_cubrir", [])),
    )

    # Se anotan ANTES de procesarlas: producirlas cuesta minutos y decenas de
    # miles de tokens, y una caida posterior las perderia enteras
    # (decisions/0047).
    if store:
        store.record_ideas(research.ideas, signature)

    log.info("researcher: %d ideas (%d duplicadas, %d fuera del universo, "
             "%.0f%% de fuente web, %d fallos de formato)",
             len(research.ideas), research.duplicates_dropped,
             research.off_universe_dropped, research.web_ratio * 100,
             research.format_failures)
    reparto_inst = Counter(i.instruments[0].lower() for i in research.ideas)
    log.info("  por instrumento: %s",
             ", ".join(f"{s} x{n}" for s, n in reparto_inst.most_common()) or "-")
    reparto = Counter(i.type for i in research.ideas)
    log.info("  por tipo: %s",
             ", ".join(f"{t} x{n}" for t, n in reparto.most_common()) or "-")

    hilos = min(MAX_IDEAS_EN_PARALELO, len(research.ideas)) or 1
    log.info("procesando %d ideas, %d en paralelo", len(research.ideas), hilos)

    def _una(par):
        n, idea = par
        try:
            return _process_idea(idea, datos, clients, memory,
                                 session_number, store, n=n,
                                 total=len(research.ideas),
                                 market_regime=market_regime,
                                 modo_debate=modo_debate, modo_stop=modo_stop)
        except SinSaldo:
            # Sin saldo NO se absorbe: ninguna idea posterior va a funcionar,
            # y tragarselo produciria veinte fallos identicos ocultando que lo
            # unico que hace falta es recargar (decisions/0051).
            raise
        except Exception as exc:  # noqa: BLE001 — ver el comentario de abajo
            # Una idea que revienta NO tumba la sesión.
            #
            # Antes propagaba, por decisión deliberada: un fallo silenciado es
            # un fallo que nadie arregla. Pero un 429 transitorio del proveedor
            # se llevó por delante veinte ideas y veinticinco minutos de
            # trabajo, y perder una de veinte es mucho mejor que perder veinte
            # (decisions/0047).
            #
            # No se silencia: se registra con su tipo y su mensaje, se cuenta
            # aparte, y se traza como ERROR. Un fallo del andamiaje aparecería
            # como veinte errores idénticos, que es más visible que uno solo.
            log.error("[%d/%d] ERROR no controlado: %s: %s",
                      n, len(research.ideas), type(exc).__name__, exc)
            fallo = StrategyOutcome(idea=idea, strategy_id=f"ERROR_{n}")
            fallo.dropped_at = DROPPED_AT_ERROR
            fallo.reason = f"{type(exc).__name__}: {exc}"
            return fallo

    with ThreadPoolExecutor(max_workers=hilos, thread_name_prefix="idea") as pool:
        # `map` devuelve en el orden de entrada aunque terminen en otro, asi que
        # `outcomes` queda ordenado por idea y no por azar de la concurrencia.
        result.outcomes = list(pool.map(_una, enumerate(research.ideas, 1)))

    # --- Segunda oleada: mejorar lo que cayo -----------------------------
    #
    # No es un reintento de las mismas: cada version propuesta es una idea
    # NUEVA que se evalua entera, con sus propios ensayos y sus propios gates.
    # Refinar heredando el presupuesto de la original seria mineria de datos
    # (decisions/0050).
    caidas = [o for o in result.outcomes
              if not o.approved and o.dropped_at != DROPPED_AT_ERROR]

    # Un fallo aqui NO puede tumbar la sesion: las ideas ya estan procesadas y
    # persistidas, y el rol de mejora es un anadido, no el proposito. En la
    # sesion 7 del piloto un error transitorio del CLI se llevo por delante el
    # cierre y las veinte ideas quedaron sin fila de sesion (decisions/0073).
    if (clients.mejorador and MEJORAR_TRAS_N_CAIDAS
            and len(caidas) >= MEJORAR_TRAS_N_CAIDAS):
        try:
            log.info("mejorador: %d ideas caidas -> pide %d versiones nuevas",
                     len(caidas), N_IDEAS_MEJORADAS)
            # En v2 el Mejorador ve las reglas que alcanzan a sus casos y el
            # mapa (decisions/0150). En el resto, `None` explícito: la llamada
            # es la de siempre.
            con_memoria = mejorador_ve_memoria(modo_memoria)
            mejora = run_mejorador(
                diagnosticos_desde(caidas), clients.mejorador,
                n_ideas=N_IDEAS_MEJORADAS,
                trace=lambda m: log.info("  %s", m),
                reglas=memory.design_rules if con_memoria else None,
                terreno=terreno_texto if con_memoria else None,
            )
            if mejora.ok and mejora.value.ideas:
                nuevas = mejora.value.ideas
                log.info("mejorador: %d versiones nuevas", len(nuevas))
                for i in nuevas:
                    log.info("    + %s -> %s %s", i.name[:48],
                             ", ".join(i.instruments), i.timeframe)
                if store:
                    store.record_ideas(nuevas, signature)

                result.ideas_generated += len(nuevas)
                result.ideas_mejoradas = len(nuevas)
                with ThreadPoolExecutor(max_workers=hilos,
                                        thread_name_prefix="mejora") as pool:
                    result.outcomes += list(pool.map(
                        lambda par: _una((par[0], par[1])),
                        enumerate(nuevas, len(research.ideas) + 1)))
            else:
                log.info("mejorador: no devolvio versiones utilizables")
        except Exception as exc:  # noqa: BLE001
            log.error("mejorador: %s: %s — la sesion sigue",
                      type(exc).__name__, str(exc)[:120])

    # --- Cerrar la memoria -------------------------------------------------
    #
    # Un solo cierre para los dos brazos (decisions/0149): anotar vetos y
    # aprobadas en orden de idea, recontrastar, generalizar y desalojar. Va
    # aquí y no dentro de los hilos: con las ideas en paralelo el orden de
    # escritura dependería de cuál terminase antes, y esta memoria alimenta el
    # prompt de la sesión siguiente.
    cerrar_memoria(result.outcomes, memory, clients, session_number, modo_memoria,
                   store, log, terreno=terreno_texto)

    # --- El reparto del portfolio -------------------------------------------
    #
    # Determinista (HRP) y barato, asi que se rehace cada sesion: su Sharpe
    # alimenta el modo exploracion/explotacion del Orchestrator, y con una
    # cadencia mas larga ese modo trabajaria con un dato viejo
    # (decisions/0068). Un fallo aqui tampoco tumba la sesion.
    if (PORTFOLIO_CADA_N_SESIONES
            and session_number % PORTFOLIO_CADA_N_SESIONES == 0
            and len(memory.active_strategies) >= PORTFOLIO_MIN_ESTRATEGIAS
            and store):
        try:
            _rehacer_portfolio(memory, store, log)
        except Exception as exc:  # noqa: BLE001
            log.error("portfolio: %s: %s — la sesion sigue",
                      type(exc).__name__, str(exc)[:120])

    memory.total_sessions += 1
    memory.total_ideas_generated += result.ideas_generated
    memory.total_ideas_similar_to_vetoed += result.similar_to_vetoed
    memory.total_approved += len(result.approved)
    memory.total_vetoed = len(memory.vetoed_strategies)

    log.info("=" * 60)
    log.info("SESION %d terminada en %.1f min | %d/%d aprobadas",
             session_number, (time.monotonic() - t0) / 60,
             len(result.approved), result.ideas_generated)
    perdidas = result.dropped_at(DROPPED_AT_ERROR)
    if perdidas:
        log.error("  %d ideas PERDIDAS por errores no controlados "
                  "(fallo nuestro o del proveedor): NO cuentan como fallo "
                  "del modelo", perdidas)
    for etapa in (DROPPED_AT_CODER, DROPPED_AT_OPTIMIZER, DROPPED_AT_GATES):
        n = result.dropped_at(etapa)
        if n:
            log.info("  caidas en %s: %d", etapa, n)
    # El motivo concreto importa mas que la etapa: es lo que dice si el sistema
    # rechaza por una razon metodologica o por un defecto del andamiaje.
    motivos = Counter(
        (o.reason or "")[:70] for o in result.outcomes if o.reason)
    for motivo, n in motivos.most_common():
        log.info("    x%d  %s", n, motivo)
    log.info("=" * 60)

    return result


# Nombres públicos para la mesa autónoma (decisions/0126): importa el
# laboratorio entero sin tocar nombres con guion bajo.
procesar_idea = _process_idea
rehacer_portfolio = _rehacer_portfolio
