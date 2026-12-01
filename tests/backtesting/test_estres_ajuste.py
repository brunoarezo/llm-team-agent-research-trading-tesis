"""El estrés de costes DENTRO del tramo de ajuste (decisions/0143).

El gate 2 de decisions/0006 hace la misma pregunta sobre el tramo de
evaluación, y por eso su motivo no puede volver al equipo. Este sí: todo lo que
mide sale de `bt_is` y de `config/costs.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.motivos import motivo_para_el_equipo
from team_agent.backtesting.engine import run_backtest
from team_agent.backtesting.estres_ajuste import (
    EstresDeAjuste, estres_de_ajuste, veto_de_ajuste)

SYMBOL, TF = "xauusd", "1h"


class _Trades:
    def __init__(self, retornos):
        self.records_readable = pd.DataFrame({"Return": list(retornos)})


class _Portfolio:
    def __init__(self, retornos):
        self.trades = _Trades(retornos)


class _Falso:
    """Lo mínimo de `BacktestResult` que este módulo toca, al estilo de
    `tests/agents/test_stop_liveness.py`."""

    def __init__(self, n_trades: int, sharpe_ratio: float, retornos=()):
        self.n_trades = n_trades
        self.sharpe_ratio = sharpe_ratio
        self.portfolio = _Portfolio(retornos)


@pytest.fixture
def ohlcv():
    n = 3000
    x = np.arange(n)
    close = 100 + 6 * np.sin(x / 5) + x * 0.002
    return pd.DataFrame(
        {"open": close, "high": close + 0.3, "low": close - 0.3,
         "close": close, "volume": np.ones(n)},
        index=pd.date_range("2024-01-01", periods=n, freq="1h"))


def test_el_sharpe_a_2x_es_menor_o_igual_que_a_1x(ohlcv):
    """Sobre el motor real: doblar el coste no puede mejorar el resultado."""
    e = pd.Series(np.arange(len(ohlcv)) % 20 == 0, index=ohlcv.index)
    x = pd.Series(np.arange(len(ohlcv)) % 20 == 10, index=ohlcv.index)
    bt = run_backtest(ohlcv, e, x, SYMBOL, TF)
    bt2 = run_backtest(ohlcv, e, x, SYMBOL, TF, cost_multiplier=2.0)
    r = estres_de_ajuste(bt, bt2, SYMBOL)
    assert r.sharpe_costes_x2 == pytest.approx(bt2.sharpe_ratio)
    assert r.sharpe_costes_x2 <= bt.sharpe_ratio + 1e-9
    assert r.coste_ida_y_vuelta_bps == pytest.approx(1.5)  # xauusd: 2*(0.40+0.35)


def test_el_ratio_es_coste_sobre_edge_bruto():
    """coste / (neta + coste): cuánto del beneficio bruto se come el coste."""
    # xauusd: 1,5 bps de ida y vuelta. Retorno neto medio = 3 bps.
    r = estres_de_ajuste(_Falso(2, 1.0, [0.0004, 0.0002]), _Falso(2, 0.5), SYMBOL)
    assert r.expectancy_neta_bps == pytest.approx(3.0)
    assert r.ratio_coste_expectancy == pytest.approx(1.5 / 4.5)


def test_sin_edge_bruto_el_ratio_no_se_calcula():
    """Con el bruto en cero o negativo el cociente no significa nada."""
    r = estres_de_ajuste(_Falso(2, -1.0, [-0.0004, -0.0002]), _Falso(2, -1.2), SYMBOL)
    assert r.ratio_coste_expectancy is None


def test_sin_operaciones_no_juzga():
    """Una estrategia que no opera la veta el piso de evidencia, no esto."""
    r = estres_de_ajuste(_Falso(0, float("nan")), _Falso(0, float("nan")), SYMBOL)
    assert r == EstresDeAjuste(None, None, 1.5, None)
    assert veto_de_ajuste(r) is None


def test_veta_si_el_edge_muere_al_doble():
    r = estres_de_ajuste(_Falso(80, 1.1, [0.0002] * 80), _Falso(80, -0.31), SYMBOL)
    problema = veto_de_ajuste(r)
    assert problema is not None
    assert "doble de costes en el tramo de ajuste" in problema
    assert "-0.31" in problema
    assert "%" in problema, "el ratio informa, aunque no vete"


def test_un_sharpe_de_cero_no_alcanza():
    """`COST_STRESS_MIN_SHARPE` es 0.0 y el gate es `<=`, igual que el de
    evaluación (`validation.py:300`)."""
    assert veto_de_ajuste(estres_de_ajuste(
        _Falso(80, 0.9, [0.0002] * 80), _Falso(80, 0.0), SYMBOL)) is not None
    assert veto_de_ajuste(estres_de_ajuste(
        _Falso(80, 0.9, [0.0002] * 80), _Falso(80, 0.01), SYMBOL)) is None


def test_un_sharpe_no_calculable_no_veta():
    """`nan` no es un suspenso: igual que en `veto_reasons`, se deja pasar."""
    r = estres_de_ajuste(_Falso(3, 0.5, [0.0002] * 3), _Falso(3, float("nan")), SYMBOL)
    assert r.sharpe_costes_x2 is None
    assert veto_de_ajuste(r) is None


def test_en_un_par_el_coste_es_la_media_de_las_patas():
    # eurusd: 2*(0.10+0.35) = 0.9 ; gbpusd: 2*(0.15+0.35) = 1.0
    r = estres_de_ajuste(_Falso(10, 1.0, [0.0001] * 10), _Falso(10, 0.4),
                         "eurusd", "gbpusd")
    assert r.coste_ida_y_vuelta_bps == pytest.approx(0.95)


def test_el_motivo_es_visible_para_el_equipo():
    """La contrapartida de este gate: a diferencia del de evaluación, su
    motivo vuelve entero a quien propone (decisions/0142)."""
    problema = veto_de_ajuste(estres_de_ajuste(
        _Falso(80, 1.1, [0.0002] * 80), _Falso(80, -0.31), SYMBOL))
    assert motivo_para_el_equipo(problema) == problema
