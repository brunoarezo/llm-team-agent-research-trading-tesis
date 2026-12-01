"""Un parámetro declarado tiene que hacer algo.

Caso real que lo origina (decisions/0033): `vol_window` daba Sharpe +0,26 y
exactamente 800 operaciones para todo valor entre 2 y 100, porque alimentaba el
escalado de la posición y el contrato devuelve solo señales booleanas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.param_liveness import check_liveness


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 600
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)),
                      index=pd.date_range("2020-01-01", periods=n, freq="h"))
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 1000.0})


def test_un_parametro_que_mueve_la_senal_esta_vivo(ohlcv):
    def signals(df, periodo):
        media = df.close.rolling(periodo).mean()
        return df.close > media, df.close < media

    r = check_liveness(signals, {"periodo": (5, 50, "int")}, ohlcv)
    assert r.ok and r.dead == []


def test_caza_el_parametro_que_solo_escala_la_posicion(ohlcv):
    """El caso real: alimenta el sizing, que el contrato descarta."""
    def signals(df, periodo, vol_objetivo):
        media = df.close.rolling(periodo).mean()
        # vol_objetivo solo entra en el tamaño, que nunca sale de la función.
        _tamano = vol_objetivo / df.close.pct_change().rolling(20).std()
        return df.close > media, df.close < media

    r = check_liveness(signals, {"periodo": (5, 50, "int"),
                                 "vol_objetivo": (0.1, 0.4, "float")}, ohlcv)
    assert not r.ok
    assert r.dead == ["vol_objetivo"]
    assert "vol_objetivo" in r.problem
    assert "tamaño de la posición" in r.problem, "el mensaje debe explicar la causa"


def test_un_parametro_no_usado_esta_muerto(ohlcv):
    def signals(df, periodo, sobrante):
        media = df.close.rolling(periodo).mean()
        return df.close > media, df.close < media

    assert check_liveness(signals, {"periodo": (5, 50, "int"),
                                    "sobrante": (1, 9, "int")}, ohlcv).dead == ["sobrante"]


def test_vivo_solo_en_una_region_no_cuenta_como_muerto(ohlcv):
    """Falso positivo que sondear solo el centro produciría.

    `ventana` no hace nada cuando `umbral` es alto —el filtro nunca se
    activa— pero sí cuando es bajo. Es un parámetro vivo, y matarlo tiraría
    una estrategia correcta. Por eso se sondean varios puntos base.
    """
    def signals(df, umbral, ventana):
        base = df.close > df.close.rolling(10).mean()
        if umbral < 5.0:
            base = base & (df.close > df.close.rolling(ventana).min())
        return base, ~base

    r = check_liveness(signals, {"umbral": (1.0, 9.0, "float"),
                                 "ventana": (5, 60, "int")}, ohlcv)
    assert r.ok, f"falso positivo: {r.dead}"


def test_un_parametro_que_revienta_se_considera_vivo(ohlcv):
    """Romper en un extremo no es lo mismo que ser inerte.

    Ese fallo lo cazan el smoke test y el optimizador; aquí marcarlo muerto
    daría un motivo de rechazo equivocado.
    """
    def signals(df, periodo):
        if periodo < 10:
            raise ValueError("periodo demasiado corto")
        media = df.close.rolling(periodo).mean()
        return df.close > media, df.close < media

    assert check_liveness(signals, {"periodo": (2, 60, "int")}, ohlcv).ok


def test_todos_los_parametros_quedan_registrados(ohlcv):
    def signals(df, a, b):
        m = df.close.rolling(a).mean()
        return df.close > m + b, df.close < m - b

    r = check_liveness(signals, {"a": (5, 40, "int"), "b": (0.5, 3.0, "float")}, ohlcv)
    assert r.checked == ["a", "b"]
    assert r.problem is None


def test_espacio_vacio_no_falla(ohlcv):
    r = check_liveness(lambda df: (None, None), {}, ohlcv)
    assert r.ok and r.checked == []
