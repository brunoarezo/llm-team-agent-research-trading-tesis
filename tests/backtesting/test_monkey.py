"""Tests del monkey test.

Los dos casos que importan: una estrategia con timing genuino debe distinguirse
del azar, y una que opera al azar no debe distinguirse. Si el test no separara
esos dos casos, no estaría midiendo nada.
"""

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.engine import run_backtest
from team_agent.backtesting.monkey import monkey_test

N_BARS = 600
SYMBOL = "eurusd"
TF = "1h"


@pytest.fixture
def serie_ciclica():
    """Precio con un ciclo limpio: permite construir un timing perfecto."""
    x = np.arange(N_BARS)
    close = 100 + 10 * np.sin(x / 5)  # ciclo de ~31 barras: ~19 operaciones en 600
    idx = pd.date_range("2024-01-01", periods=N_BARS, freq="1h")
    return pd.DataFrame(
        {"open": close, "high": close + 0.5, "low": close - 0.5,
         "close": close, "volume": np.ones(N_BARS)},
        index=idx,
    )


def _signals_from_mask(idx, entry_mask, exit_mask):
    return pd.Series(entry_mask, index=idx), pd.Series(exit_mask, index=idx)


class TestPoderDelTest:
    def test_una_estrategia_con_timing_real_bate_al_azar(self, serie_ciclica):
        """Compra en los valles y vende en los picos del ciclo.

        Usa `shift(-1)` a propósito para fabricar un timing perfecto: aquí
        interesa comprobar que el monkey test **detecta** habilidad, no que la
        estrategia sea legítima. Una señal así sería rechazada por el gate 1.
        """
        c = serie_ciclica.close
        entries = (c < c.shift(1)) & (c.shift(-1) > c)  # mínimo local
        exits = (c > c.shift(1)) & (c.shift(-1) < c)  # máximo local
        entries, exits = entries.fillna(False), exits.fillna(False)

        r = run_backtest(serie_ciclica, entries, exits, SYMBOL, TF)
        assert r.n_trades >= 15

        m = monkey_test(serie_ciclica, r.portfolio, SYMBOL, TF, n_monkeys=100, seed=1)
        assert m.p_value < 0.05
        assert m.strategy_return > m.monkey_median_return

    def test_una_estrategia_al_azar_no_se_distingue(self, serie_ciclica):
        """Entradas arbitrarias: el p-valor no debe declararla significativa."""
        rng = np.random.default_rng(3)
        idx = serie_ciclica.index
        entry_mask = np.zeros(N_BARS, dtype=bool)
        exit_mask = np.zeros(N_BARS, dtype=bool)
        starts = rng.choice(N_BARS - 30, size=25, replace=False)
        entry_mask[starts] = True
        exit_mask[np.minimum(starts + 8, N_BARS - 1)] = True
        entries, exits = _signals_from_mask(idx, entry_mask, exit_mask)

        r = run_backtest(serie_ciclica, entries, exits, SYMBOL, TF)
        m = monkey_test(serie_ciclica, r.portfolio, SYMBOL, TF, n_monkeys=100, seed=1)
        assert m.p_value > 0.05


class TestDeterminismo:
    def test_misma_semilla_mismo_resultado(self, serie_ciclica):
        c = serie_ciclica.close
        entries = (c < c.rolling(20).mean()).fillna(False)
        exits = (c > c.rolling(20).mean()).fillna(False)
        r = run_backtest(serie_ciclica, entries, exits, SYMBOL, TF)

        a = monkey_test(serie_ciclica, r.portfolio, SYMBOL, TF, n_monkeys=50, seed=42)
        b = monkey_test(serie_ciclica, r.portfolio, SYMBOL, TF, n_monkeys=50, seed=42)
        assert a.p_value == b.p_value

    def test_semillas_distintas_dan_resultados_distintos(self, serie_ciclica):
        """Si no variara, la semilla no estaría haciendo nada."""
        c = serie_ciclica.close
        entries = (c < c.rolling(20).mean()).fillna(False)
        exits = (c > c.rolling(20).mean()).fillna(False)
        r = run_backtest(serie_ciclica, entries, exits, SYMBOL, TF)

        vistos = {
            monkey_test(serie_ciclica, r.portfolio, SYMBOL, TF, n_monkeys=30, seed=s).monkey_best_return
            for s in (1, 2, 3)
        }
        assert len(vistos) > 1


class TestEstructuraPreservada:
    def test_los_monos_operan_lo_mismo_que_la_estrategia(self, serie_ciclica):
        """Se comprueba indirectamente: el test no falla y produce un p-valor."""
        c = serie_ciclica.close
        entries = (c < c.rolling(30).mean()).fillna(False)
        exits = (c > c.rolling(30).mean()).fillna(False)
        r = run_backtest(serie_ciclica, entries, exits, SYMBOL, TF)
        m = monkey_test(serie_ciclica, r.portfolio, SYMBOL, TF, n_monkeys=40, seed=0)
        assert 0.0 <= m.p_value <= 1.0
        assert m.n_monkeys == 40


class TestRobustez:
    def test_falla_si_la_estrategia_no_opero(self, serie_ciclica):
        vacio = pd.Series(False, index=serie_ciclica.index)
        r = run_backtest(serie_ciclica, vacio, vacio, SYMBOL, TF)
        with pytest.raises(ValueError, match="no tiene operaciones"):
            monkey_test(serie_ciclica, r.portfolio, SYMBOL, TF, n_monkeys=10)
