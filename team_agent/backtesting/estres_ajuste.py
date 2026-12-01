"""Estrés de costes DENTRO del tramo de ajuste.

Fuente: decisions/0143. Amplía la tabla de gates de decisions/0006.

POR QUÉ UN GATE MÁS, Y POR QUÉ AQUÍ
    El gate 2 re-evalúa la estrategia con costes al doble sobre el tramo de
    EVALUACIÓN. Es de los que más matan, y su motivo no puede volver a quien
    propone: lleva una cifra de ese tramo (decisions/0049). El equipo se entera
    de que la idea murió y no de por qué.

    La misma pregunta sobre el tramo de ajuste sí se puede contar entera, y se
    puede hacer ANTES de la validación. Solo se equivoca hacia el lado
    conservador: el Sharpe del tramo de ajuste está inflado —es el tramo sobre
    el que se seleccionó entre 25 ensayos— así que si ni siquiera él sobrevive
    a 2× no hay edge que discutir.

    El invariante real es de DATOS, no de orden: el motivo y las dos cifras de
    este gate se construyen solo con el tramo de ajuste. El backtest base del
    tramo de evaluación (`bt_oos`) SÍ corre antes y se persiste —el plan exige
    guardar IS/OOS antes del gate para medir después su poder predictivo—,
    pero ningún consumidor lo lee para una idea vetada aquí. Lo que se ahorra
    por cada idea muerta: los backtests de validación a 1×/1,5×/2×, el monkey
    test y las llamadas a Challenger, Evaluator y Risk Manager. No se ahorra
    el backtest base de evaluación (nota de 2026-10-02 en decisions/0143).

NO SE RE-BUSCA
    El backtest a 2× usa los MISMOS parámetros que ya eligió el optimizador. No
    es una búsqueda más, así que no añade ensayos al Deflated Sharpe ni gasta
    presupuesto de MinBTL (decisions/0019, 0072).

EL RATIO SOLO INFORMA
    `ratio_coste_expectancy` no veta nadie: es para que el Mejorador y el
    Forense puedan distinguir "el edge es fino" de "el edge no existe". Un 60 %
    dice que el problema es el spread y se ataca alargando la tenencia o
    subiendo de timeframe, no cambiando de indicador.

EL MOTIVO NO LLEVA ";"
    `motivo_para_el_equipo` (team_agent/agents/motivos.py) parte el motivo por
    ";" y juzga cada fragmento por separado. Si el detalle del ratio fuera un
    fragmento propio separado por ";" quedaría con el prefijo "los costes se
    llevan..." que no está en la lista blanca, y se recortaría justo la cifra
    que este gate existe para mostrar. Por eso el ratio va entre paréntesis,
    dentro del mismo fragmento que el prefijo ya aprobado.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from team_agent.config import gates
from team_agent.config.costs import cost_for


@dataclass(frozen=True)
class EstresDeAjuste:
    """Todo medido sobre `bt_is`. Nada de esto sale del tramo de ajuste."""

    # Sharpe del tramo de ajuste con el coste al doble. `None` si no hay
    # operaciones o si el motor no pudo calcularlo.
    sharpe_costes_x2: float | None
    # Retorno medio por operación en puntos básicos, NETO al coste nominal.
    expectancy_neta_bps: float | None
    # Coste de ida y vuelta del instrumento, en bps del nocional. En un par, la
    # media de las dos patas: cada apertura paga las dos, al 50 % de nocional.
    coste_ida_y_vuelta_bps: float
    # coste / beneficio BRUTO por operación. `None` si el bruto no es positivo:
    # el cociente no significaría nada.
    ratio_coste_expectancy: float | None


def _coste_bps(symbol: str, symbol_b: str | None) -> float:
    rt = cost_for(symbol).round_trip_bps
    if symbol_b is None:
        return rt
    return (rt + cost_for(symbol_b).round_trip_bps) / 2


def estres_de_ajuste(bt_is, bt_is_x2, symbol: str,
                     symbol_b: str | None = None) -> EstresDeAjuste:
    """`bt_is` y `bt_is_x2` son el mismo backtest del tramo de ajuste, con el
    coste nominal y con el doble."""
    coste = _coste_bps(symbol, symbol_b)
    if not bt_is.n_trades:
        # Sin operaciones no hay nada que juzgar: la veta el piso de evidencia,
        # y afirmar aquí que su edge no aguanta los costes describiría mal por
        # qué cayó (mismo criterio que `revisar_stop`).
        return EstresDeAjuste(None, None, coste, None)

    sharpe = float(bt_is_x2.sharpe_ratio)
    sharpe_x2 = None if math.isnan(sharpe) else sharpe

    # `BacktestResult.expectancy` está en caja, no en bps. La columna "Return"
    # de `records_readable` es el retorno por operación ya neto de comisiones.
    retornos = bt_is.portfolio.trades.records_readable["Return"]
    neta_bps = float(retornos.mean()) * 1e4
    bruto_bps = neta_bps + coste
    ratio = coste / bruto_bps if bruto_bps > 0 else None

    return EstresDeAjuste(sharpe_x2, neta_bps, coste, ratio)


def veto_de_ajuste(e: EstresDeAjuste) -> str | None:
    """Devuelve el motivo, o `None` si la estrategia puede seguir.

    El umbral es el mismo `COST_STRESS_MIN_SHARPE` del gate 2, y con la misma
    comparación `<=`: son la misma pregunta sobre tramos distintos, y dos
    umbrales serían dos criterios que habría que justificar por separado.
    """
    if e.sharpe_costes_x2 is None:
        return None
    if e.sharpe_costes_x2 > gates.COST_STRESS_MIN_SHARPE:
        return None
    detalle = ""
    if e.ratio_coste_expectancy is not None:
        detalle = (f", y los costes se llevan el "
                   f"{e.ratio_coste_expectancy:.0%} del beneficio bruto por "
                   f"operación")
    return (f"el edge no sobrevive al doble de costes en el tramo de ajuste "
            f"(Sharpe {e.sharpe_costes_x2:.2f} con costes x2{detalle})")
