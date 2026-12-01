# tests/backtesting/test_stop.py
"""El stop del motor: que corte, que corte intrabarra, y que no mire al futuro.

Fuente: decisions/0117 y el diseño en
docs/superpowers/specs/2026-09-09-stop-loss-declarado-design.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.engine import run_backtest


@pytest.fixture
def caida():
    """Una serie que sube y después se desploma sin rebotar.

    Sin stop, la operación aguanta la caída entera; con stop, sale antes.
    """
    idx = pd.date_range("2024-01-01", periods=120, freq="1h")
    precio = np.concatenate([
        np.linspace(100, 110, 40),   # sube
        np.linspace(110, 70, 80),    # se desploma
    ])
    c = pd.Series(precio, index=idx)
    return pd.DataFrame(
        {"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1.0},
        index=idx)


def _senales(df):
    ent = pd.Series(False, index=df.index); ent.iloc[35] = True
    sal = pd.Series(False, index=df.index); sal.iloc[-2] = True
    return ent, sal


class TestElStopCorta:
    def test_sin_stop_la_perdida_es_mayor(self, caida):
        ent, sal = _senales(caida)
        sin = run_backtest(caida, ent, sal, "eurusd", "1h")
        con = run_backtest(caida, ent, sal, "eurusd", "1h", stop_atr=1.0)
        peor_sin = sin.portfolio.trades.records_readable["Return"].min()
        peor_con = con.portfolio.trades.records_readable["Return"].min()
        assert peor_con > peor_sin, (
            f"el stop no cortó nada: sin={peor_sin:.4f} con={peor_con:.4f}")

    def test_cuenta_cuantas_cerro_el_stop(self, caida):
        ent, sal = _senales(caida)
        r = run_backtest(caida, ent, sal, "eurusd", "1h", stop_atr=1.0)
        assert r.n_stops >= 1

    def test_sin_stop_no_cuenta_ninguno(self, caida):
        ent, sal = _senales(caida)
        r = run_backtest(caida, ent, sal, "eurusd", "1h")
        assert r.n_stops == 0


class TestAntiLookahead:
    def test_el_stop_no_cierra_en_la_barra_que_genero_la_senal(self, caida):
        """La señal de `i` se ejecuta en la apertura de `i+1`: un stop que
        cerrara en `i` estaría usando el recorrido de una barra en la que la
        posición todavía no existía (decisions/0074)."""
        ent, sal = _senales(caida)
        r = run_backtest(caida, ent, sal, "eurusd", "1h", stop_atr=1.0)
        t = r.portfolio.trades.records_readable
        # iterrows() y no itertuples(): con pandas 3.0.5, itertuples() renombra
        # a posicionales ("_1", "_2"...) las columnas cuyo nombre no es un
        # identificador Python válido -- "Exit Timestamp" tiene espacio -- y
        # _asdict() deja de tener esas claves. iterrows() preserva los nombres
        # originales; el assert es idéntico al del brief.
        for _, fila in t.iterrows():
            assert fila["Exit Timestamp"] > fila["Entry Timestamp"], (
                "una operación se cerró en su propia barra de señal")


class TestNoRompeLoExistente:
    def test_sin_stop_da_exactamente_lo_de_antes(self, caida):
        """El brazo por defecto no puede moverse ni un decimal."""
        ent, sal = _senales(caida)
        a = run_backtest(caida, ent, sal, "eurusd", "1h")
        b = run_backtest(caida, ent, sal, "eurusd", "1h", stop_atr=None)
        assert a.sharpe_ratio == b.sharpe_ratio
        assert a.n_trades == b.n_trades
