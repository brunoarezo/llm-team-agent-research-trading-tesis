"""[5] Evaluator — mide la estrategia y la sitúa frente a lo ya aprobado.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[5].

LAS MÉTRICAS SON DETERMINISTAS; EL LLM SOLO NARRA
    Sharpe, Sortino, Calmar, drawdown, profit factor y esperanza salen de
    VectorBT y del `ValidationReport`, que son idénticos para los cuatro
    equipos. El modelo no los recalcula ni los interpreta a su manera: solo
    escribe el resumen que leerá el Risk Manager.

    Es deliberado. Si el Evaluator pudiera producir números propios, las
    diferencias entre equipos mezclarían dos cosas: cómo mide cada modelo y cómo
    razona. La tesis quiere medir lo segundo.

vs_memory_percentile ES UNA VARIABLE MEDIDA, NO UN CRITERIO
    Se calcula y se guarda, pero **no entra en el prompt**. Entraba hasta
    decisions/0054, y creaba un trinquete: la base de comparación son las ya
    aprobadas, que por definición son lo mejor que el equipo ha encontrado, así
    que el listón subía solo cada vez que se aprobaba algo.

    Con una única aprobada de Sharpe 1,67, las 62 candidatas evaluadas después
    —incluida uná de 1,66— recibieron "supera al 0% de las estrategias ya
    aprobadas". El Evaluator lo escribía en su narrativa y el Risk Manager lo
    leía como un hecho en contra.

    Para la tesis es además un confuso entre equipos: un equipo que acierta
    pronto se sube su propio listón y aprueba menos después, así que el número
    de aprobadas mediría en parte el orden en que tuvo suerte. El criterio de
    aprobación tiene que ser absoluto y estar congelado, igual para los cuatro.

    Si una estrategia aporta o no al conjunto es una pregunta legítima, pero es
    de construcción de cartera —el HRP del Portfolio Creator— y no de si la
    estrategia es válida.

vs_memory_percentile EN LA SESIÓN 1
    Con la memoria vacía no hay base contra la que comparar, así que el campo es
    `None` y no cero. Cero significaría "peor que todas", que es una afirmación
    distinta de "todavía no hay con qué comparar".
"""

from __future__ import annotations

from team_agent.agents.coder import LLMClient
from team_agent.backtesting.engine import BacktestResult
from team_agent.backtesting.sondas import ResultadoSonda
from team_agent.schemas.evaluation import (
    EvaluatorOutput,
    ObjecionFalsable,
    ValidationReport,
)
from team_agent.schemas.memory import TeamMemory
from team_agent.schemas.strategy import OptimizerOutput


def memory_percentile(sharpe: float, memory: TeamMemory) -> float | None:
    """Percentil de esta estrategia frente a las ya aprobadas del equipo.

    Devuelve `None` si la memoria está vacía: en la sesión 1 no hay base y
    fingir un número sería inventar evidencia.
    """
    previas = [s.sharpe_ratio for s in memory.active_strategies + memory.dormant_strategies]
    if not previas:
        return None
    return sum(1 for p in previas if sharpe > p) / len(previas)


def build_prompt(
    optimizer_output: OptimizerOutput,
    backtest: BacktestResult,
    report: ValidationReport,
    percentile: float | None = None,  # se conserva por compatibilidad; no se usa
) -> str:
    """Idéntico para los cuatro equipos (decisions/0004)."""
    return f"""Resume esta estrategia para quien tiene que decidir si se aprueba.

ESTRATEGIA
  {optimizer_output.strategy_idea.name} ({optimizer_output.strategy_idea.type})
  Parámetros: {optimizer_output.best_params}

RESULTADO FUERA DE MUESTRA
  Sharpe: {backtest.sharpe_ratio:.2f}   Sortino: {backtest.sortino_ratio:.2f}   Calmar: {backtest.calmar_ratio:.2f}
  Profit factor: {backtest.profit_factor:.2f}   Esperanza por operación: {backtest.expectancy:.4f}
  Drawdown máximo: {backtest.max_drawdown:.1%}   Aciertos: {backtest.win_rate:.1%}
  Operaciones: {backtest.n_trades}

DENTRO FRENTE A FUERA DE MUESTRA
  Sharpe dentro: {optimizer_output.insample_sharpe:.2f}
  Sharpe fuera: {optimizer_output.outsample_sharpe:.2f}
  Diferencia: {optimizer_output.insample_sharpe - optimizer_output.outsample_sharpe:.2f}

ROBUSTEZ
  Meseta: {report.plateau_width:.0%} de la malla   Deflated Sharpe: {report.deflated_sharpe}
  Sharpe con el doble de costes: {report.sharpe_at_2x_costs:.2f}

Escribe entre tres y cinco frases. Céntrate en lo que un tercero necesita saber
para decidir: qué sostiene el resultado y qué lo pone en duda. No repitas los
números uno por uno — interpreta lo que significan juntos."""


def _ensamblar(
    optimizer_output: OptimizerOutput,
    backtest: BacktestResult,
    percentile: float | None,
    narrativa: str,
) -> EvaluatorOutput:
    """El `EvaluatorOutput` es el mismo objeto en ronda 1 y en ronda 2: lo
    único que cambia entre ambas es qué prompt generó `narrativa`."""
    return EvaluatorOutput(
        strategy_name=optimizer_output.strategy_idea.name,
        sharpe_ratio=backtest.sharpe_ratio,
        sortino_ratio=backtest.sortino_ratio,
        max_drawdown=backtest.max_drawdown,
        calmar_ratio=backtest.calmar_ratio,
        profit_factor=backtest.profit_factor,
        expectancy=backtest.expectancy,
        win_rate=backtest.win_rate,
        total_return=backtest.total_return,
        n_trades=backtest.n_trades,
        overfitting_flag=optimizer_output.overfitting_flag,
        insample_vs_outsample_gap=optimizer_output.insample_sharpe - optimizer_output.outsample_sharpe,
        regime_performance={},
        vs_memory_percentile=percentile,
        narrative=narrativa,
    )


def run_evaluator(
    optimizer_output: OptimizerOutput,
    backtest: BacktestResult,
    validation_report: ValidationReport,
    team_memory: TeamMemory,
    llm: LLMClient,
) -> EvaluatorOutput:
    """Ensambla las métricas deterministas y pide al modelo solo la narrativa."""
    percentile = memory_percentile(backtest.sharpe_ratio, team_memory)
    narrativa = llm.complete(
        build_prompt(optimizer_output, backtest, validation_report, percentile)
    ).strip()
    return _ensamblar(optimizer_output, backtest, percentile, narrativa)


def build_prompt_ronda2(
    optimizer_output: OptimizerOutput,
    backtest: BacktestResult,
    report: ValidationReport,
    objecion: ObjecionFalsable,
    resultado: ResultadoSonda,
) -> str:
    """La segunda lectura cuantitativa, con la medición extra ya hecha.

    Recibe **el número**, nunca el veredicto adversarial. Los dos roles ven la
    misma evidencia nueva y ninguno lee al otro: es lo que permite que la tasa
    de desacuerdo de decisions/0023 siga midiendo dos lecturas independientes.
    """
    return f"""{build_prompt(optimizer_output, backtest, report)}

MEDICIÓN ADICIONAL ({resultado.sonda})
Se corrió una prueba extra sobre el eje «{objecion.eje}»:

  {resultado.resumen}

Reescribe tu resumen teniendo en cuenta también esto. Si no cambia tu lectura,
dilo y explica por qué no la cambia."""


def run_evaluator_ronda2(
    optimizer_output: OptimizerOutput,
    backtest: BacktestResult,
    validation_report: ValidationReport,
    team_memory: TeamMemory,
    objecion: ObjecionFalsable,
    resultado: ResultadoSonda,
    llm: LLMClient,
) -> EvaluatorOutput:
    """Como `run_evaluator`, pero con la narrativa de la segunda ronda.

    Las métricas deterministas son las mismas: lo único que cambia es el texto
    que leerá el Risk Manager.
    """
    percentile = memory_percentile(backtest.sharpe_ratio, team_memory)
    narrativa = llm.complete(
        build_prompt_ronda2(optimizer_output, backtest, validation_report,
                            objecion, resultado)
    ).strip()
    return _ensamblar(optimizer_output, backtest, percentile, narrativa)
