"""Tests del detector de lookahead.

Cada test usa una señal cuya propiedad se conoce de antemano: las limpias deben
pasar y cada mecanismo conocido de fuga del futuro debe ser cazado. Si este
detector fallara, los resultados de la tesis quedarían inflados sin que ninguna
métrica lo delatara.
"""

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.lookahead import detect_lookahead, has_lookahead


@pytest.fixture
def ohlcv():
    """Serie con tendencia: aparecen máximos nuevos a lo largo de todo el tramo.

    Es deliberado. Sobre una serie lateral cuyo máximo cae al principio, una
    fórmula que usa `close.max()` da el mismo valor con o sin futuro, así que
    no habría fuga efectiva que detectar (ver el docstring del módulo).
    """
    n = 300
    rng = np.random.default_rng(7)
    close = pd.Series(100 + np.cumsum(rng.normal(0.15, 1, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {
            "open": close.shift(1).fillna(100).to_numpy(),
            "high": (close + 1).to_numpy(),
            "low": (close - 1).to_numpy(),
            "close": close.to_numpy(),
            "volume": rng.integers(1, 100, n),
        },
        index=idx,
    )


# --- Señales limpias: solo miran hacia atrás -------------------------------

def sma_cross(df):
    return df.close.rolling(20).mean() > df.close.rolling(50).mean()


def previous_bar_breakout(df):
    return df.close > df.high.rolling(10).max().shift(1)


def rolling_zscore(df):
    r = df.close.rolling(30)
    return (df.close - r.mean()) / r.std()


# --- Señales con fuga: cada una usa un mecanismo distinto ------------------

def peeks_next_bar(df):
    """El clásico: mira el cierre de la barra siguiente."""
    return df.close.shift(-1) > df.close


def centered_window(df):
    """La ventana centrada incluye barras futuras."""
    return df.close > df.close.rolling(21, center=True).mean()


def backfilled(df):
    """bfill arrastra valores desde el futuro hacia atrás."""
    masked = df.close.where(df.close > df.close.median())
    return masked.bfill() > df.close


def normalized_by_whole_series(df):
    """Normalizar con el máximo de toda la serie usa datos aún no conocidos.

    Se devuelve el valor continuo, no un booleano: es así como el Coder debe
    exponer sus indicadores intermedios (ver TestLimitacionConocida).
    """
    return df.close / df.close.max()


class TestSenalesLimpias:
    @pytest.mark.parametrize("fn", [sma_cross, previous_bar_breakout, rolling_zscore])
    def test_no_reporta_falsos_positivos(self, ohlcv, fn):
        assert detect_lookahead(fn, ohlcv) == []


class TestSenalesConFuga:
    @pytest.mark.parametrize(
        "fn", [peeks_next_bar, centered_window, backfilled, normalized_by_whole_series]
    )
    def test_caza_cada_mecanismo(self, ohlcv, fn):
        assert has_lookahead(fn, ohlcv)

    def test_reporta_posicion_y_valores(self, ohlcv):
        hits = detect_lookahead(peeks_next_bar, ohlcv)
        assert hits
        h = hits[0]
        assert h.value_full != h.value_truncated
        assert 0 <= h.position < len(ohlcv)


class TestContrato:
    def test_acepta_dataframe_de_varias_columnas(self, ohlcv):
        def dos_columnas(df):
            return pd.DataFrame({"limpia": sma_cross(df), "sucia": peeks_next_bar(df)})

        columnas = {h.column for h in detect_lookahead(dos_columnas, ohlcv)}
        assert columnas == {"sucia"}

    def test_pasa_parametros_a_la_senal(self, ohlcv):
        def parametrizada(df, period):
            return df.close.rolling(period).mean()

        assert detect_lookahead(parametrizada, ohlcv, period=15) == []

    def test_rechaza_senal_desalineada(self, ohlcv):
        with pytest.raises(ValueError, match="alineada"):
            detect_lookahead(lambda df: df.close.iloc[:-5], ohlcv)

    def test_rechaza_serie_demasiado_corta(self):
        n = 10
        corta = pd.DataFrame(
            {"close": np.arange(n, dtype=float)},
            index=pd.date_range("2024-01-01", periods=n, freq="1h"),
        )
        with pytest.raises(ValueError, match="corta"):
            detect_lookahead(lambda df: df.close, corta)

    def test_los_nan_de_calentamiento_no_son_lookahead(self, ohlcv):
        """Una media larga deja NaN al principio en ambos cálculos: no es fuga."""
        assert detect_lookahead(lambda df: df.close.rolling(100).mean(), ohlcv) == []

    def test_es_determinista(self, ohlcv):
        assert detect_lookahead(peeks_next_bar, ohlcv) == detect_lookahead(peeks_next_bar, ohlcv)


class TestLimitacionConocida:
    """Un umbral booleano puede ocultar la fuga, y por eso el Coder debe
    exponer los indicadores intermedios además de la señal final."""

    @pytest.fixture
    def meseta_y_salto(self):
        """Sube hasta 110, se queda plana, y salta a 200 al final.

        En las sondas, max(0..pos)=110 y max(todo)=200, así que el valor
        continuo difiere siempre. Con un umbral bajo, en cambio, ambos quedan
        del mismo lado y la diferencia desaparece.
        """
        n = 200
        close = np.concatenate([
            np.linspace(100, 110, 100),
            110 + np.sin(np.arange(90) / 5),
            np.full(10, 200.0),
        ])
        idx = pd.date_range("2024-01-01", periods=n, freq="1h")
        return pd.DataFrame(
            {"open": close, "high": close + 1, "low": close - 1,
             "close": close, "volume": np.ones(n)},
            index=idx,
        )

    def test_el_continuo_delata_la_fuga(self, meseta_y_salto):
        assert has_lookahead(lambda df: df.close / df.close.max(), meseta_y_salto)

    def test_el_umbral_la_enmascara(self, meseta_y_salto):
        """Mismo cálculo, ya umbralado: ambas versiones dan True y no se ve.

        Es la razón de que el contrato del Coder pida los indicadores
        intermedios y no solo la señal final.
        """
        assert not has_lookahead(
            lambda df: (df.close / df.close.max()) > 0.3, meseta_y_salto
        )
