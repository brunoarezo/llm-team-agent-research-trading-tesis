"""Tests del motor de backtesting.

El caso decisivo es el primero: verificar contra el precio de llenado real que
la ejecución ocurre en la apertura de la barra siguiente. Si esa regla se
rompiera, todos los resultados de la tesis quedarían inflados y ninguna otra
métrica lo delataría.
"""

import math

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.engine import run_backtest


def bars(opens, closes=None, freq="1h"):
    n = len(opens)
    closes = closes if closes is not None else [o + 1 for o in opens]
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    return pd.DataFrame(
        {
            "open": opens,
            "high": [max(o, c) + 1 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 1 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1] * n,
        },
        index=idx,
    )


def signals(df, entry_at, exit_at):
    e = pd.Series(False, index=df.index)
    x = pd.Series(False, index=df.index)
    e.iloc[entry_at] = True
    x.iloc[exit_at] = True
    return e, x


class TestAntiLookahead:
    def test_llena_en_la_apertura_de_la_barra_siguiente(self):
        df = bars([100, 110, 120, 130, 140, 150])
        e, x = signals(df, 0, 2)
        rec = run_backtest(df, e, x, "eurusd", "1h").portfolio.trades.records_readable
        assert rec["Avg Entry Price"].iloc[0] == pytest.approx(110.0)  # open[1]
        assert rec["Avg Exit Price"].iloc[0] == pytest.approx(130.0)  # open[3]

    def test_no_captura_el_salto_que_dispara_la_senal(self):
        """Un salto entre el cierre de la barra de señal y la apertura siguiente
        pertenece al futuro: la estrategia no debe cobrarlo."""
        df = bars([100, 200, 201, 202], closes=[101, 200, 201, 202])
        e, x = signals(df, 0, 2)
        rec = run_backtest(df, e, x, "eurusd", "1h").portfolio.trades.records_readable
        # Si se hubiera llenado al cierre de la barra 0 (101) se habría quedado
        # con el salto entero hasta 200.
        assert rec["Avg Entry Price"].iloc[0] == pytest.approx(200.0)

    def test_anula_la_senal_de_la_ultima_barra(self):
        """No hay barra siguiente donde ejecutarla."""
        df = bars([100, 110, 120])
        e, x = signals(df, 2, 2)
        assert run_backtest(df, e, x, "eurusd", "1h").n_trades == 0


class TestCostes:
    def test_el_multiplicador_reduce_el_retorno(self):
        df = bars(list(range(100, 160, 2)))
        e, x = signals(df, 0, 20)
        base = run_backtest(df, e, x, "xagusd", "1h", cost_multiplier=1.0)
        estres = run_backtest(df, e, x, "xagusd", "1h", cost_multiplier=2.0)
        assert estres.total_return < base.total_return

    def test_usa_el_coste_del_instrumento(self):
        """La plata es mucho más cara que el euro: mismo trade, menos retorno."""
        df = bars(list(range(100, 160, 2)))
        e, x = signals(df, 0, 20)
        barato = run_backtest(df, e, x, "eurusd", "1h")
        caro = run_backtest(df, e, x, "xagusd", "1h")
        assert caro.total_return < barato.total_return


class TestRobustez:
    def test_sin_operaciones_devuelve_nan_sin_romperse(self):
        df = bars([100, 110, 120])
        vacio = pd.Series(False, index=df.index)
        r = run_backtest(df, vacio, vacio, "eurusd", "1h")
        assert r.n_trades == 0
        assert math.isnan(r.sharpe_ratio)

    def test_rechaza_longitudes_distintas(self):
        df = bars([100, 110, 120])
        corta = pd.Series([True, False], index=df.index[:2])
        with pytest.raises(ValueError, match="longitud"):
            run_backtest(df, corta, corta, "eurusd", "1h")

    def test_rechaza_timeframe_no_soportado(self):
        df = bars([100, 110, 120])
        e, x = signals(df, 0, 1)
        with pytest.raises(ValueError, match="no soportado"):
            run_backtest(df, e, x, "eurusd", "1d")

    def test_profit_factor_infinito_si_no_hubo_perdidas(self):
        df = bars([100, 110, 120, 130])
        e, x = signals(df, 0, 2)
        assert math.isinf(run_backtest(df, e, x, "eurusd", "1h").profit_factor)


class TestATR:
    def test_es_la_media_movil_del_rango_verdadero(self):
        """Rango verdadero = max(h-l, |h-c_prev|, |l-c_prev|)."""
        import pandas as pd
        from team_agent.backtesting.engine import atr

        idx = pd.date_range("2024-01-01", periods=5, freq="1h")
        df = pd.DataFrame({
            "open":  [10.0, 11.0, 12.0, 13.0, 14.0],
            "high":  [11.0, 12.0, 13.0, 14.0, 15.0],
            "low":   [ 9.0, 10.0, 11.0, 12.0, 13.0],
            "close": [10.0, 11.0, 12.0, 13.0, 14.0],
            "volume": [1.0] * 5,
        }, index=idx)
        # TR de la barra 1 en adelante: max(2, |12-10|, |10-10|) = 2
        resultado = atr(df, 2)
        assert resultado.iloc[-1] == pytest.approx(2.0)

    def test_no_usa_datos_futuros(self):
        """El ATR de la barra i no puede depender de la barra i+1."""
        import pandas as pd
        from team_agent.backtesting.engine import atr

        idx = pd.date_range("2024-01-01", periods=30, freq="1h")
        rng = np.random.default_rng(7)
        close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 30)), index=idx)
        df = pd.DataFrame({
            "open": close, "high": close + 1, "low": close - 1,
            "close": close, "volume": 1.0}, index=idx)

        completo = atr(df, 5)
        truncado = atr(df.iloc[:20], 5)
        pd.testing.assert_series_equal(completo.iloc[:20], truncado)
