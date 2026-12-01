"""Un par recorre la cadena entera sobre datos reales.

Los tests de cada pieza no bastan: lo que rompe al integrar es el encaminamiento
de los dos instrumentos, su alineación y que cada gate reciba el backtest de las
dos patas y no el de una (decisions/0043).

No usa ningún modelo: la estrategia está escrita a mano, así que lo que se
ejercita es el andamiaje.
"""

from __future__ import annotations

import pytest

from team_agent.agents.code_contract import compile_strategy, smoke_test_par
from team_agent.agents.optimizer import run_optimizer
from team_agent.agents.param_liveness import check_liveness
from team_agent.backtesting.engine import run_pair_backtest
from team_agent.backtesting.lookahead import detect_lookahead
from team_agent.backtesting.validation import ValidationInput, run_validation
from team_agent.data.provider import SplitProvider, es_par, par_de
from team_agent.schemas.strategy import StrategyIdea

REVERSION_DE_SPREAD = '''import pandas as pd

PARAM_SPACE = {"ventana": (50, 300, "int"), "umbral_z": (1.0, 3.0, "float")}


def indicators(df_a, df_b, ventana, umbral_z):
    spread = df_a["close"] / df_b["close"]
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    return pd.DataFrame({"ratio": spread, "z": (spread - media) / desv})


def generate_signals(df_a, df_b, ventana, umbral_z):
    z = indicators(df_a, df_b, ventana, umbral_z)["z"]
    salida = (z.abs() < 0.5).fillna(False)
    return ((z < -umbral_z).fillna(False), salida,
            (z > umbral_z).fillna(False), salida)
'''


@pytest.fixture(scope="module")
def idea():
    return StrategyIdea(
        name="Reversión del ratio oro/plata", source="self-generated",
        type="pares", rationale="dos metales preciosos comparten factor común",
        entry_condition="el ratio se aleja de su media",
        exit_condition="el ratio vuelve a su media",
        instruments=["xauusd", "xagusd"], timeframe="4h",
        risk_profile="moderate", regime_fit=["sideways"], param_hints={})


@pytest.fixture(scope="module")
def datos(idea):
    return par_de(idea, SplitProvider())


def test_la_idea_se_reconoce_como_par(idea):
    assert es_par(idea)


def test_los_dos_instrumentos_llegan_alineados(datos):
    (a, b, tf), (is_a, is_b), (oos_a, oos_b) = datos
    assert (a, b, tf) == ("xauusd", "xagusd", "4h")
    assert is_a.index.equals(is_b.index)
    assert oos_a.index.equals(oos_b.index)
    assert len(is_a) > 1000, "el tramo de ajuste se quedó sin barras al alinear"


def test_el_contrato_y_el_smoke_test_lo_aceptan(datos):
    _, (is_a, is_b), _ = datos
    m = compile_strategy(REVERSION_DE_SPREAD, es_par=True)
    assert m.es_par
    assert smoke_test_par(m, is_a.tail(3000), is_b.tail(3000),
                          {"ventana": 100, "umbral_z": 2.0}) == []


def test_no_usa_datos_futuros(datos):
    """El scan trunca LOS DOS marcos en la misma posición."""
    _, (is_a, is_b), _ = datos
    m = compile_strategy(REVERSION_DE_SPREAD, es_par=True)
    hits = detect_lookahead(m.indicators, is_a.tail(4000), is_b.tail(4000),
                            ventana=100, umbral_z=2.0)
    assert hits == []


def test_los_dos_parametros_estan_vivos(datos):
    _, (is_a, is_b), _ = datos
    m = compile_strategy(REVERSION_DE_SPREAD, es_par=True)
    r = check_liveness(m.generate_signals, m.param_space,
                       is_a.tail(3000), is_b.tail(3000))
    assert r.ok, f"parámetros dados por muertos: {r.dead}"


def test_el_optimizador_recorre_el_par(datos):
    (a, b, tf), (is_a, is_b), _ = datos
    m = compile_strategy(REVERSION_DE_SPREAD, es_par=True)
    r = run_optimizer(m.generate_signals, m.param_space, is_a, a, tf,
                      "PAR_test", n_trials=6, ohlcv_b=is_b, symbol_b=b)
    assert len(r.trials) == 6
    assert r.n_ensayos_con_operaciones > 0, "ninguna configuración operó"


def test_los_gates_reciben_el_backtest_de_LAS_DOS_patas(datos):
    (a, b, tf), _, (oos_a, oos_b) = datos
    m = compile_strategy(REVERSION_DE_SPREAD, es_par=True)
    params = {"ventana": 120, "umbral_z": 2.0}
    señales = m.generate_signals(oos_a, oos_b, **params)
    bt = run_pair_backtest(oos_a, oos_b, *señales, a, b, tf)
    assert bt.n_trades > 0

    dentro = señales[0] | señales[2]
    fuera = señales[1] | señales[3]
    informe = run_validation(ValidationInput(
        ohlcv=oos_a, entries=dentro, exits=fuera, symbol=a, timeframe=tf,
        signal_fn=m.indicators, params=params,
        ohlcv_b=oos_b, symbol_b=b, señales_par=señales,
        n_monkeys=50,
    ))

    # El reparto por activo deja de ser la constante 1,0 y dice algo.
    assert set(informe.pnl_share_by_asset) == {a, b}
    assert sum(informe.pnl_share_by_asset.values()) == pytest.approx(1.0, abs=0.01)

    # El estrés de costes castiga a las dos patas.
    assert informe.sharpe_at_2x_costs < informe.sharpe_at_1x_costs

    # La referencia es la cartera 50/50, no cero.
    assert informe.sharpe_referencia is not None
    assert informe.tiempo_en_mercado is not None
    assert 0.0 < informe.tiempo_en_mercado <= 1.0
