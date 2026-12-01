"""[7] Risk Manager — punto de control final, con poder de veto absoluto.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[7], con el
scope acotado de decisions/0007 y los gates de decisions/0006 y 0017.

LOS GATES DECIDEN ANTES QUE EL MODELO
    Si la batería determinista encuentra un motivo de veto, la estrategia se
    rechaza **sin consultar al LLM**. No es una optimización de coste: es que
    esos gates no son opinables. Un lookahead lo es con independencia de lo
    convincente que suene un argumento, y dejar que un modelo pueda revocarlos
    abriría exactamente la puerta que el pre-registro cierra.

    Al modelo se le pregunta solo cuando los gates ya pasaron. Ahí sí hay
    juicio: pesar la lectura del Evaluator contra la del Challenger.

EL VETO LLEVA SCOPE ACOTADO
    Un veto describe la combinación concreta que se rechaza —esta idea, este
    activo, este timeframe— y nunca una familia entera. Vetar por familia es lo
    que secó el espacio de búsqueda del repo preview: las prohibiciones se
    acumulan, el Researcher las hereda y el sistema se estrecha solo hasta
    dejar de producir (decisions/0007).

SIN DICTAMEN ADVERSARIAL NO HAY APROBACIÓN TÁCITA
    Si el Challenger no consiguió emitir su dictamen, eso se le dice al modelo
    explícitamente. Una ausencia de objeciones porque nadie objetó no es lo
    mismo que una ausencia de objeciones tras buscarlas.
"""

from __future__ import annotations

from team_agent.agents.coder import LLMClient
from team_agent.backtesting.sondas import ResultadoSonda
from team_agent.backtesting.validation import veto_reasons
from team_agent.config.settings import HRP_MAX_WEIGHT
from team_agent.llm.structured import StructuredResult, ask_structured
from team_agent.schemas.evaluation import (
    ChallengerOutput,
    EvaluatorOutput,
    ObjecionFalsable,
    RiskManagerOutput,
    ValidationReport,
)
from team_agent.schemas.strategy import OptimizerOutput

# Veredicto del Challenger que veta por sí solo, sin consultar al modelo.
AUTO_VETO_VERDICT = "STRONG_REJECT"

# Orden de severidad de `ChallengerOutput.overall_verdict` (más alto = más
# duro), el mismo orden documentado en el Literal de
# team_agent/schemas/evaluation.py. `rastro_del_debate` lo usa para saber si
# el veredicto de la ronda 2 se ablandó o se endureció respecto al de la
# ronda 1 — no basta con que sean distintos, hay que saber en qué dirección.
_SEVERIDAD_VEREDICTO = {"STRONG_REJECT": 3, "WEAK_REJECT": 2, "NEUTRAL": 1, "SUPPORT": 0}


def build_scope(optimizer_output: OptimizerOutput, symbol: str, timeframe: str) -> dict:
    """La combinación concreta que se rechaza, nunca una familia entera."""
    return {
        "strategy_type": optimizer_output.strategy_idea.type,
        "symbol": symbol,
        "timeframe": timeframe,
    }


def auto_veto_challenger(challenger: ChallengerOutput | None) -> list[str]:
    """La mitad del veto determinista que depende del dictamen adversarial.

    Está separada porque en el brazo `arbitrado` (decisions/0095) las dos
    mitades se aplican en momentos distintos: los gates ANTES del debate —si
    vetan, no hay nada que debatir— y esta DESPUÉS, sobre el veredicto de la
    ronda 2. Así el `STRONG_REJECT` abre el debate en vez de cerrarlo, y la
    objeción tiene que sobrevivir a su propia prueba.

    En `una_pasada` las dos se siguen aplicando juntas y en el mismo punto.
    """
    if challenger is not None and challenger.overall_verdict == AUTO_VETO_VERDICT:
        return [f"el Challenger la rechaza de plano: {challenger.key_argument}"]
    return []


def deterministic_veto(
    report: ValidationReport,
    challenger: ChallengerOutput | None,
    timeframe: str,
    n_trades_is: int,
    n_trades_oos: int,
) -> list[str]:
    """Motivos que vetan sin que intervenga ningún modelo.

    En `una_pasada` las dos mitades (los gates puros y el auto-veto del
    Challenger) se aplican juntas, en el mismo punto que hoy — ver
    `auto_veto_challenger` para por qué en `arbitrado` se separan.
    """
    return (veto_reasons(report, timeframe, n_trades_is, n_trades_oos)
            + auto_veto_challenger(challenger))


def rastro_del_debate(
    objecion: ObjecionFalsable,
    resultado: ResultadoSonda,
    refutada: bool | None,
    verdict_r1: str,
    verdict_r2: str | None,
) -> str:
    """Qué pasó en el debate, para que el Risk Manager lo pese.

    Lo que más informa no es el veredicto final sino si el Challenger honró el
    criterio que él mismo fijó antes de ver el número. Un adversario que
    sostiene su objeción después de que su propia prueba la refutó está
    diciendo algo sobre su fiabilidad, y quien decide debe verlo.

    `verdict_r2` es `None` cuando la ronda 2 no llegó a dictaminar. Eso NO es
    lo mismo que «repitió el veredicto de la ronda 1», y confundirlos es
    justo el error que la rama de abajo evita.
    """
    if refutada is None:
        desenlace = "no se pudo medir, así que la objeción sigue en pie sin resolver"
    elif verdict_r2 not in _SEVERIDAD_VEREDICTO:
        # La ronda 2 del Challenger no llegó a emitir un dictamen dentro del
        # Literal de cuatro valores. ESTA RAMA TIENE UN LLAMADOR VIVO:
        # `ejecutar_debate` pasa `verdict_r2=None` siempre que la ronda 2 no
        # dictaminó —reventó, o no consiguió el formato—. Ahí
        # `challenger_final` sigue siendo el objeto de la ronda 1, así que
        # pasar su veredicto haría que este rastro dijera "SOSTUVO la
        # objeción" sobre un modelo que no llegó a hablar, y con `refutada`
        # medida de verdad eso acusaría de deshonestidad a un fallo de
        # infraestructura.
        #
        # La ausencia de segundo dictamen no es un quinto veredicto que se
        # pueda comparar en severidad contra la ronda 1: no hay "ablandó",
        # "endureció" ni "sostuvo" que afirmar, porque nadie dictó una segunda
        # vez. Lo único honesto es decir que la ronda 1 sigue en pie y, ya que
        # `refutada` se mide con independencia del Challenger de ronda 2 (la
        # sonda corre sobre el backtest, no sobre el LLM), contar qué mostró
        # la prueba. Cualquier otro llamador que pase un veredicto fuera del
        # Literal —una cadena vacía, un marcador de "sin dictamen"— cae aquí
        # con la misma lectura.
        desenlace = (
            "la ronda 2 no produjo un veredicto: el de la ronda 1 "
            f"({verdict_r1}) sigue en pie. La prueba "
            + ("retiró la objeción" if refutada else "no retiró la objeción")
        )
    elif refutada and verdict_r1 == verdict_r2:
        desenlace = ("su criterio se cumplió y aun así SOSTUVO la objeción: "
                     "no honró lo que había declarado de antemano")
    elif refutada and _SEVERIDAD_VEREDICTO[verdict_r2] < _SEVERIDAD_VEREDICTO[verdict_r1]:
        desenlace = "su criterio se cumplió y ablandó el veredicto"
    elif refutada:
        # Libre en la ronda 2 para razonar sobre lo que quiera, no solo sobre
        # la objeción falsada: el veredicto puede endurecerse en vez de
        # ablandarse pese a que la prueba retiró la objeción. Decirlo tal
        # cual, sin llamarlo "ablandó", es lo que evita que el rastro le
        # mienta a quien decide sobre la dirección del cambio.
        desenlace = ("su criterio se cumplió pero el veredicto se endureció: "
                     "pasó de {} a {} pese a que la prueba retiraba la objeción"
                     ).format(verdict_r1, verdict_r2)
    else:
        desenlace = "su criterio no se cumplió: la objeción quedó respaldada por la medición"

    medido = "no medible" if resultado.valor is None else f"{resultado.valor:.2f}"
    # Un veredicto fuera del Literal no se enseña tal cual: "→ después: None"
    # se leería como un valor, y lo que hubo fue una ausencia.
    mostrado_r2 = (verdict_r2 if verdict_r2 in _SEVERIDAD_VEREDICTO
                   else "sin dictamen")
    return f"""RASTRO DEL DEBATE
  Objeción: {objecion.enunciado}
  Prueba pedida: {objecion.sonda} — retiraba la objeción si el valor quedaba
    {"por encima" if objecion.direccion == "por_encima" else "por debajo"} de {objecion.umbral}
  Resultado: {medido}  ({resultado.resumen})
  Veredicto antes: {verdict_r1} → después: {mostrado_r2}
  Desenlace: {desenlace}"""


def _frente_a_no_hacer_nada(report: ValidationReport) -> str:
    """Contra qué se compara la estrategia, con la exposición tenida en cuenta.

    El Risk Manager no veía nada de esto: le llegaba "Sharpe 1,50" y, por la
    narrativa del Evaluator o del Challenger, un "comprar y mantener dio 1,68"
    suelto. Con eso vetó una estrategia sobre oro que estaba en mercado un
    tercio del tiempo y superaba en 0,40 a entrar al azar con esa misma
    exposición (decisions/0066).

    Es el mismo bloque que ya recibe el Challenger: si los dos roles razonan
    sobre la misma comparación, no pueden discrepar por tener datos distintos.
    """
    def num(v, fmt="{:.2f}"):
        return "no disponible" if v is None else fmt.format(v)

    return f"""FRENTE A NO HACER NADA
  tiempo dentro del mercado: {num(report.tiempo_en_mercado, "{:.0%}")}
  Sharpe de la estrategia: {num(report.sharpe_at_1x_costs)}
  Sharpe de comprar y mantener el mismo activo: {num(report.sharpe_referencia)}
  Sharpe que daría ENTRAR AL AZAR con esa misma exposición: {num(report.sharpe_sin_habilidad)}
  caída máxima de la estrategia: {num(report.dd_estrategia, "{:.1%}")}
  caída máxima de comprar y mantener: {num(report.dd_referencia, "{:.1%}")}

  **Batir a comprar y mantener NO es el listón.** Una estrategia dentro del
  mercado la mitad del tiempo acumula la mitad del retorno pero solo la raíz de
  la mitad de la volatilidad, así que exigirle el Sharpe completo del activo es
  pedirle habilidad positiva solo para empatar. La comparación que dice si hay
  habilidad es contra **entrar al azar con esa misma exposición**.

  Empatar con el activo estando menos tiempo dentro y con menos caída máxima
  es aportar, no quedarse corto: el capital que no está comprometido queda
  libre y el riesgo asumido es menor."""


def build_prompt(
    evaluator: EvaluatorOutput,
    challenger: ChallengerOutput | None,
    report: ValidationReport,
    rastro: str | None = None,
) -> str:
    """Idéntico para los cuatro equipos (decisions/0004).

    `rastro` solo llega en `arbitrado`, cuando hubo una objeción falsable y se
    corrió su ronda 2 (decisions/0095). En `una_pasada` queda en `None` y el
    prompt no cambia ni un carácter frente al de siempre — es la condición de
    referencia del ablation, así que la interpolación no puede dejar ni una
    línea en blanco de más cuando no hay rastro.
    """
    if challenger is None:
        bloque_challenger = (
            "  El agente adversarial NO consiguió emitir dictamen.\n"
            "  Trátalo como falta de información, no como ausencia de objeciones."
        )
    else:
        bloque_challenger = f"""  Sobreajuste: {challenger.overfitting_risk}
  Dependencia de régimen: {challenger.regime_dependency_risk}
  Fragilidad a costes: {challenger.cost_fragility_risk}
  Concentración: {challenger.concentration_risk}
  Lookahead: {challenger.lookahead_risk}
  Decay: {challenger.decay_risk}
  Veredicto: {challenger.overall_verdict}
  Objeción principal: {challenger.key_argument}"""

    bloque_rastro = f"\n{rastro}\n" if rastro else ""

    return f"""Decide si esta estrategia entra en el portfolio.

Ya superó todos los controles automáticos, así que la pregunta no es si es
válida sino si **merece capital**. Puedes vetarla igualmente si el balance entre
las dos lecturas siguientes no te convence.

LECTURA CUANTITATIVA
{evaluator.narrative}

  Sharpe: {evaluator.sharpe_ratio:.2f}   Profit factor: {evaluator.profit_factor:.2f}
  Drawdown máximo: {evaluator.max_drawdown:.1%}   Operaciones: {evaluator.n_trades}
  Diferencia dentro/fuera de muestra: {evaluator.insample_vs_outsample_gap:.2f}

LECTURA ADVERSARIAL
{bloque_challenger}
{bloque_rastro}
{_frente_a_no_hacer_nada(report)}

ROBUSTEZ MEDIDA
  Deflated Sharpe: {report.deflated_sharpe}   Meseta: {report.plateau_width:.0%}
  Sharpe con el doble de costes: {report.sharpe_at_2x_costs:.2f}

Responde APPROVE o VETO.

Si vetas, `reason` debe decir **qué** falla, en una frase, de forma que sirva
para no repetir el error. No escribas prohibiciones generales del estilo "evitar
este tipo de estrategia": el motivo se aplicará solo a esta combinación concreta
de idea, activo y timeframe.

`position_size_hint` es el porcentaje del portfolio que sugerirías si apruebas,
entre 0 y 1; deja 0 si vetas."""


def run_risk_manager(
    optimizer_output: OptimizerOutput,
    evaluator_output: EvaluatorOutput,
    challenger_output: ChallengerOutput | None,
    validation_report: ValidationReport,
    llm: LLMClient,
    symbol: str,
    timeframe: str,
    n_trades_is: int,
    n_trades_oos: int,
    rastro: str | None = None,
) -> RiskManagerOutput:
    """Aplica los gates deterministas y, solo si pasan, consulta al modelo.

    `rastro` solo lo pasa el brazo `arbitrado`; en `una_pasada` queda en
    `None` y llega intacto a `build_prompt`, que con `None` no cambia nada
    (decisions/0095).
    """
    scope = build_scope(optimizer_output, symbol, timeframe)

    motivos = deterministic_veto(
        validation_report, challenger_output, timeframe, n_trades_is, n_trades_oos
    )
    if motivos:
        return RiskManagerOutput(
            decision="VETO",
            reason="; ".join(motivos),
            veto_scope=scope,
            position_size_hint=None,
        )

    resultado: StructuredResult = ask_structured(
        llm,
        build_prompt(evaluator_output, challenger_output, validation_report, rastro),
        RiskManagerOutput,
    )

    if not resultado.ok:
        # Sin dictamen no se aprueba: el silencio del modelo no es un permiso.
        return RiskManagerOutput(
            decision="VETO",
            reason="el Risk Manager no consiguió emitir una decisión con el formato exigido",
            veto_scope=scope,
            position_size_hint=None,
        )

    decision: RiskManagerOutput = resultado.value
    return decision.model_copy(
        update={
            "veto_scope": scope if decision.decision == "VETO" else None,
            # La sugerencia es solo eso: el peso real lo fija el HRP. Se acota
            # al máximo de concentración para que un modelo optimista no pueda
            # proponer una posición que el Portfolio Creator no aceptaría.
            "position_size_hint": (
                max(0.0, min(decision.position_size_hint or 0.0, HRP_MAX_WEIGHT))
                if decision.decision == "APPROVE"
                else None
            ),
        }
    )
