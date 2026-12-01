"""Batería de gates: produce el ValidationReport que consume el equipo.

Fuente: decisions/0006 (los cinco gates), 0013 (pisos de evidencia) y 0009 (el
informe va al Evaluator y al Challenger por igual).

QUÉ ES Y QUÉ NO ES
    Este módulo es **determinista**: los mismos datos producen el mismo informe
    para los cuatro equipos. Es deliberado — es la capa que hace comparable el
    experimento. Lo que varía entre equipos es cómo razona cada modelo sobre
    estos mismos números, no los números.

    El informe se calcula UNA vez, antes del Evaluator y del Challenger, y se
    entrega a ambos. Así el Challenger puede responder sus seis preguntas con
    evidencia sin leer la narrativa del Evaluator, que es lo que preserva su
    independencia adversarial (decisions/0009).

ORDEN DE EJECUCIÓN
    El scan de lookahead corre primero y por separado: es el más barato y evita
    gastar cien iteraciones de optimización sobre código con fuga.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from team_agent.backtesting.deflated_sharpe import DeflatedSharpe, deflated_sharpe_ratio
from team_agent.backtesting.engine import run_backtest, run_pair_backtest
from team_agent.backtesting.lookahead import detect_lookahead
from team_agent.backtesting.monkey import DEFAULT_N_MONKEYS, monkey_test
from team_agent.backtesting.walk_forward import assess_walk_forward, plateau_width
from team_agent.config import gates
from team_agent.config.costs import COST_STRESS_MULTIPLIERS
from team_agent.backtesting.referencia import contrastar, contrastar_par
from team_agent.config.preregistration import config_sha
from team_agent.schemas.evaluation import ValidationReport


@dataclass
class ValidationInput:
    """Todo lo que hace falta para validar una estrategia."""

    ohlcv: pd.DataFrame
    entries: pd.Series
    exits: pd.Series
    symbol: str
    timeframe: str

    # Segunda pata, para estrategias de par (decisions/0043). `entries` y
    # `exits` siguen describiendo "está dentro del mercado", que es lo que
    # necesitan la sonda de costes y el tiempo en mercado; `señales_par` lleva
    # las cuatro series con las que se reconstruye el backtest de las dos patas.
    ohlcv_b: pd.DataFrame | None = None
    symbol_b: str | None = None
    señales_par: tuple | None = None

    # Gate 1 — la función de señales y sus parámetros, para sondear el futuro.
    signal_fn: Callable | None = None
    params: dict = field(default_factory=dict)

    # Gate 3 — tabla de ensayos del Optimizer.
    trials: pd.DataFrame | None = None
    param_cols: list[str] = field(default_factory=list)
    metric_col: str = "metric"
    plateau_floor: float = gates.PLATEAU_FLOOR

    # Gate 4 — PnL de cada sub-ventana, recortadas DENTRO del in-sample.
    wf_window_pnls: list[pd.Series] | None = None

    # Gate 5 — semilla obligatoria contra la selección por remuestreo.
    monkey_seed: int = 0
    n_monkeys: int = DEFAULT_N_MONKEYS

    # Gate 6 — cuántas configuraciones probó el Optimizer para llegar aquí.
    # Sin este dato el Sharpe no se puede corregir por sesgo de selección.
    n_optimizer_trials: int = 1

    # La distancia de stop que el Optimizer eligió, en múltiplos de ATR
    # (decisions/0117). Va aquí porque **la estrategia es el código más su
    # stop**: sin este dato los gates juzgarían una estrategia sin protección y
    # el análisis mediría después la que sí la tiene, aprobando un objeto y
    # midiendo otro. Afecta a todo lo que sale de `_backtest` —el estrés de
    # costes, que VETA— y, por venir de `base.portfolio`, también al monkey test
    # y al contraste contra no-hacer-nada.
    #
    # Con `None` —el brazo `sin_stop`, y todo llamador que no lo pase— el
    # informe sale idéntico al de antes: `run_backtest` desactiva el stop.
    # Los pares quedan fuera: `run_pair_backtest` no acepta stop.
    stop_atr: float | None = None

    # Gate 6 — retornos del tramo de AJUSTE, que es donde ocurrió la selección.
    #
    # El resto de este objeto describe el tramo de evaluación, y por eso hace
    # falta pasarlos aparte. Sin ellos el DSR no se calcula: aplicarlo a los
    # retornos de evaluación mide una cosa distinta (decisions/0052).
    retornos_ajuste: pd.Series | None = None


def _es_par(inp: ValidationInput) -> bool:
    return inp.ohlcv_b is not None and inp.señales_par is not None


def _backtest(inp: ValidationInput, cost_multiplier: float = 1.0):
    """Backtestea la estrategia, sea de un instrumento o de un par.

    Un solo sitio decide: si el estrés de costes y la medida base usaran
    caminos distintos, un par quedaría comparándose consigo mismo mal medido y
    el gate de costes no significaría nada (decisions/0043).
    """
    if _es_par(inp):
        return run_pair_backtest(
            inp.ohlcv, inp.ohlcv_b, *inp.señales_par,
            inp.symbol, inp.symbol_b, inp.timeframe, cost_multiplier=cost_multiplier,
        )
    return run_backtest(
        inp.ohlcv, inp.entries, inp.exits, inp.symbol, inp.timeframe,
        cost_multiplier=cost_multiplier,
        # El stop viaja con la estrategia en TODAS las medidas del informe, la
        # base y las de estrés de costes por igual: si solo lo llevara una, el
        # gate de costes compararía dos objetos distintos.
        stop_atr=inp.stop_atr,
    )


def _cost_stress(inp: ValidationInput) -> dict[float, float]:
    """Sharpe a cada multiplicador de costes."""
    return {
        m: _backtest(inp, cost_multiplier=m).sharpe_ratio
        for m in COST_STRESS_MULTIPLIERS
    }


def _reparto_por_activo(inp: ValidationInput, records, pnl) -> dict[str, float]:
    if not len(pnl):
        return {}
    if not _es_par(inp):
        return {inp.symbol: 1.0}
    nombres = {"A": inp.symbol, "B": inp.symbol_b}
    etiquetas = records["Column"].map(nombres)
    return _pnl_shares(pnl, etiquetas)


def _pnl_shares(pnl: pd.Series, labels: pd.Series) -> dict[str, float]:
    """Reparto del PnL por etiqueta, en fracción del PnL bruto total.

    Se normaliza sobre el valor absoluto: si se usara la suma neta, una pata
    perdedora podría producir fracciones mayores que 1 o negativas y el reparto
    dejaría de ser legible.
    """
    if len(pnl) == 0:
        return {}
    gross = float(pnl.abs().sum())
    if gross == 0:
        return {}
    return {
        str(k): float(v / gross)
        for k, v in pnl.groupby(labels).apply(lambda s: s.abs().sum()).items()
    }


def dsr_del_ajuste(
    retornos_ajuste: pd.Series,
    n_trials: int,
    trials: pd.DataFrame | None,
    metric_col: str,
    timeframe: str,
) -> DeflatedSharpe | None:
    """El DSR sobre el tramo de ajuste, o None si la muestra no da.

    Una sola función para el gate y para `StrategyOutcome.dsr_ajuste`: el
    número que ve el equipo tiene que ser el mismo que juzga el gate
    (decisions/0163).
    """
    trial_sharpes = (
        trials[metric_col].dropna()
        if trials is not None and metric_col in getattr(trials, "columns", [])
        else None
    )
    try:
        return deflated_sharpe_ratio(
            retornos_ajuste,
            n_trials,
            trial_sharpes,
            # Los ensayos guardan Sharpe anualizados; el DSR trabaja por
            # barra. Sin esta conversión el umbral sale ~100x alto
            # (decisions/0029).
            trial_sharpes_timeframe=timeframe,
        )
    except ValueError:
        return None  # muestra insuficiente o retornos constantes


def run_validation(inp: ValidationInput) -> ValidationReport:
    """Ejecuta los cinco gates y devuelve la evidencia, sin juzgarla.

    Decidir qué se aprueba es trabajo de `veto_reasons` y del Risk Manager;
    aquí solo se mide.
    """
    lookahead_columns: list[str] = []
    if inp.signal_fn is not None:
        marcos = (inp.ohlcv, inp.ohlcv_b) if inp.ohlcv_b is not None else (inp.ohlcv,)
        hits = detect_lookahead(inp.signal_fn, *marcos, **inp.params)
        lookahead_columns = sorted({h.column for h in hits})

    sharpes = _cost_stress(inp)
    base = _backtest(inp)

    width = neighbour_min = None
    if inp.trials is not None and inp.param_cols:
        width = plateau_width(inp.trials, inp.param_cols, inp.metric_col, inp.plateau_floor)
        usable = inp.trials.dropna(subset=[inp.metric_col])
        if not usable.empty:
            neighbour_min = float(usable[inp.metric_col].min())

    wf = assess_walk_forward(inp.wf_window_pnls) if inp.wf_window_pnls else None

    monkey = None
    if base.n_trades > 0:
        # `base` ya lleva el stop, pero los monos NO, y es deliberado: la nula
        # es "el azar con la misma exposición", y ponerle stop la convierte en
        # otra estrategia, con lo que el p-valor pasaría a contestar una
        # pregunta distinta de la que su nombre promete. Lo que se asume a
        # cambio -que un edge que venga del stop y no de la señal no se
        # distinga aquí- está declarado en decisions/0118.
        monkey = monkey_test(
            inp.ohlcv,
            base.portfolio,
            inp.symbol,
            inp.timeframe,
            n_monkeys=inp.n_monkeys,
            seed=inp.monkey_seed,
        )

    dsr = None
    # El DSR corrige el sesgo de SELECCIÓN, así que se calcula sobre el tramo
    # donde hubo selección: el de ajuste, el mismo del que salen los ensayos.
    # Sin esos retornos no se calcula, en vez de calcularlo sobre el tramo
    # equivocado, que es lo que se hacía hasta decisions/0052.
    if base.n_trades > 0 and inp.retornos_ajuste is not None:
        dsr = dsr_del_ajuste(inp.retornos_ajuste, inp.n_optimizer_trials,
                             inp.trials, inp.metric_col, inp.timeframe)

    records = base.portfolio.trades.records_readable
    pnl = records["PnL"] if len(records) else pd.Series(dtype=float)

    # Contra qué se compara todo lo anterior: no tener estrategia.
    contraste = (
        contrastar_par(inp.ohlcv, inp.ohlcv_b, base.portfolio.returns(),
                       inp.entries, inp.exits, inp.timeframe)
        if _es_par(inp) else
        contrastar(inp.ohlcv, base.portfolio.returns(),
                   inp.entries, inp.exits, inp.timeframe)
    )

    return ValidationReport(
        lookahead_columns=lookahead_columns,
        sharpe_at_1x_costs=sharpes[1.0],
        sharpe_at_1_5x_costs=sharpes[1.5],
        sharpe_at_2x_costs=sharpes[2.0],
        plateau_width=width,
        plateau_neighbor_min=neighbour_min,
        wf_profitable_windows=wf.profitable_windows if wf else None,
        wf_total_windows=wf.n_windows if wf else None,
        wf_equity_r2=wf.equity_r2 if wf else None,
        wf_slope_per_trade=wf.slope_per_trade if wf else None,
        monkey_p_value=monkey.p_value if monkey else None,
        monkey_n_samples=monkey.n_monkeys if monkey else None,
        deflated_sharpe=dsr.deflated if dsr else None,
        n_optimizer_trials=inp.n_optimizer_trials,
        expected_max_sharpe_by_chance=dsr.benchmark_sharpe if dsr else None,
        # Una estrategia se valida sobre un instrumento; el reparto por activo
        # cobra sentido al agregar en el Portfolio Creator.
        tiempo_en_mercado=contraste.tiempo_en_mercado,
        retorno_referencia=contraste.retorno_referencia,
        sharpe_referencia=contraste.sharpe_referencia,
        sharpe_sin_habilidad=contraste.sharpe_sin_habilidad,
        dd_estrategia=contraste.dd_estrategia,
        dd_referencia=contraste.dd_referencia,
        # Con un solo instrumento vale siempre 1,0 y no es un criterio
        # (decisions/0036). En un par sí reparte, y dice si una pata sostiene
        # todo el resultado, que para un par es la pregunta central.
        pnl_share_by_asset=_reparto_por_activo(inp, records, pnl),
        pnl_share_by_direction=_pnl_shares(pnl, records["Direction"]) if len(pnl) else {},
        config_sha=config_sha(),
    )


def veto_reasons(
    report: ValidationReport,
    timeframe: str,
    n_trades_is: int,
    n_trades_oos: int,
) -> list[str]:
    """Motivos de veto automático. Lista vacía = la estrategia pasa los gates.

    Solo aplica los gates que vetan: los independientes del tamaño de muestra
    (1-3) siempre, y el piso de evidencia de decisions/0013. Los gates 4 y 5 se
    registran en el informe pero su umbral vinculante queda pendiente del
    diseño fino de validación.

    El estrés de costes sobre el tramo de AJUSTE no está aquí: corre antes de
    `run_validation`, en `graph/session.py`, y vive en
    `backtesting/estres_ajuste.py` (decisions/0143). Si veta, esta función ni
    se llama.
    """
    reasons: list[str] = []

    # Partido en dos (decisions/0142): la mitad que se mide sobre el tramo de
    # AJUSTE puede volver al equipo, y la del tramo de evaluación no. Con el
    # texto único "11 IS / 13 OOS" no había forma de dejar pasar una sin la
    # otra. El gate sigue siendo `gates.has_sufficient_evidence` (exige el
    # piso en ambos tramos); el texto que reporta cada mitad por separado
    # depende de cuál de los dos conteos quedó corto.
    if not gates.has_sufficient_evidence(timeframe, n_trades_is, n_trades_oos):
        floor = gates.min_trades(timeframe)
        if n_trades_is < floor:
            reasons.append(
                f"evidencia insuficiente en el tramo de ajuste: {n_trades_is} "
                f"operaciones, se exigen {floor}"
            )
        if n_trades_oos < floor:
            reasons.append(
                f"evidencia insuficiente en el tramo de evaluación: {n_trades_oos} "
                f"operaciones, se exigen {floor}"
            )

    if report.lookahead_columns:
        reasons.append(f"lookahead en {report.lookahead_columns}")

    if not np.isnan(report.sharpe_at_2x_costs):
        if report.sharpe_at_2x_costs <= gates.COST_STRESS_MIN_SHARPE:
            reasons.append(
                f"el edge no sobrevive al doble de costes "
                f"(Sharpe {report.sharpe_at_2x_costs:.2f})"
            )

    if report.plateau_width is not None and report.plateau_width < gates.MIN_PLATEAU_WIDTH:
        reasons.append(
            f"sin meseta: solo el {report.plateau_width:.0%} de la malla supera el piso"
        )

    if report.deflated_sharpe is not None:
        # Un cálculo fallido NO es un aprobado: `nan < umbral` es False y el
        # gate pasaría en silencio, que es justo lo que no puede ocurrir.
        if np.isnan(report.deflated_sharpe):
            reasons.append(
                "no se pudo calcular el Deflated Sharpe: sin ese dato no hay "
                "forma de descartar que el resultado venga del sesgo de selección"
            )
        elif report.deflated_sharpe < gates.MIN_DEFLATED_SHARPE:
            reasons.append(
                f"el Sharpe no sobrevive al sesgo de selección: DSR {report.deflated_sharpe:.2f} "
                f"tras {report.n_optimizer_trials} ensayos"
            )

    return reasons
