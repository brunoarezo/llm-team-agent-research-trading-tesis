"""Los indicadores, en estilo escalar, contra la expresión de pandas que copian.

Por qué existe este módulo: `iATR` e `iRSI` de MQL5 usan suavizado de Wilder y
las estrategias del repo usan media móvil simple sobre el True Range y
`ewm(alpha=1/periodo)` sobre el RSI. No son la misma función, así que el port
tiene que traer las suyas.

Escribirlas primero acá —con bucles, sin pandas, igual que en MQL5— permite
verificarlas contra pandas AHORA, y deja el `.mqh` como transliteración de algo
ya comprobado en vez de una traducción a ciegas.

`ewm` es la que más fácil se porta mal: pandas usa `adjust=True` por defecto, que
NO es la recursión habitual `y = a*x + (1-a)*y`. Es un cociente de dos sumas
ponderadas, y se calcula recursivamente llevando numerador y denominador.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.mt5.indicadores_referencia import (
    atr_simple,
    ewm_media,
    rolling_max,
    rolling_mean,
    rolling_min,
    rsi_ewm,
    true_range,
)

NAN = float("nan")


@pytest.fixture(scope="module")
def serie():
    rng = np.random.default_rng(11)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200))))


@pytest.fixture(scope="module")
def velas():
    rng = np.random.default_rng(5)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.008, 200))))
    open_ = close.shift(1).bfill()
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.003, 200))),
            "low": np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.003, 200))),
            "close": close,
        }
    )


def _igual(obtenido: list[float], esperado: pd.Series, tol: float = 1e-12):
    a = np.array(obtenido, dtype=float)
    b = esperado.to_numpy(dtype=float)
    assert len(a) == len(b)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    ok = ~np.isnan(a)
    np.testing.assert_allclose(a[ok], b[ok], rtol=tol, atol=tol)


class TestRolling:
    @pytest.mark.parametrize("periodo", [2, 5, 20, 71])
    def test_media_replica_a_pandas(self, serie, periodo):
        _igual(
            rolling_mean(serie.tolist(), periodo),
            serie.rolling(window=periodo, min_periods=periodo).mean(),
        )

    @pytest.mark.parametrize("periodo", [2, 14, 43])
    def test_maximo_replica_a_pandas(self, serie, periodo):
        _igual(
            rolling_max(serie.tolist(), periodo),
            serie.rolling(window=periodo, min_periods=periodo).max(),
        )

    @pytest.mark.parametrize("periodo", [2, 14, 43])
    def test_minimo_replica_a_pandas(self, serie, periodo):
        _igual(
            rolling_min(serie.tolist(), periodo),
            serie.rolling(window=periodo, min_periods=periodo).min(),
        )

    def test_las_primeras_son_nan_y_no_cero(self, serie):
        """Un cero se toma por dato y dispara señales que no existen."""
        r = rolling_mean(serie.tolist(), 10)
        assert all(np.isnan(v) for v in r[:9])
        assert not np.isnan(r[9])

    def test_periodo_mayor_que_la_serie_da_todo_nan(self):
        assert all(np.isnan(v) for v in rolling_mean([1.0, 2.0, 3.0], 10))


class TestEwm:
    """El que más se porta mal: pandas usa `adjust=True`, no la recursión simple."""

    @pytest.mark.parametrize("periodo", [2, 7, 14])
    def test_replica_a_pandas_con_adjust_por_defecto(self, serie, periodo):
        _igual(
            ewm_media(serie.tolist(), alpha=1.0 / periodo, min_periods=periodo),
            serie.ewm(alpha=1.0 / periodo, min_periods=periodo).mean(),
        )

    def test_no_es_la_recursion_ingenua(self, serie):
        """Si lo fuera, este módulo no haría falta. Se comprueba que difieren."""
        alpha = 0.5
        correcto = np.array(ewm_media(serie.tolist(), alpha, min_periods=1))

        ingenuo = [serie.iloc[0]]
        for x in serie.iloc[1:]:
            ingenuo.append(alpha * x + (1 - alpha) * ingenuo[-1])

        assert not np.allclose(correcto[:20], np.array(ingenuo)[:20])

    def test_los_nan_iniciales_no_arrancan_la_media(self, serie):
        """`diff()` deja un NaN al principio: pandas lo salta, el port también."""
        con_nan = [NAN] + serie.tolist()
        _igual(
            ewm_media(con_nan, alpha=0.5, min_periods=2),
            pd.Series(con_nan).ewm(alpha=0.5, min_periods=2).mean(),
        )


class TestTrueRangeYAtr:
    def test_true_range_replica_a_pandas(self, velas):
        prev = velas["close"].shift(1)
        esperado = pd.concat(
            [
                velas["high"] - velas["low"],
                (velas["high"] - prev).abs(),
                (velas["low"] - prev).abs(),
            ],
            axis=1,
        ).max(axis=1)

        _igual(
            true_range(
                velas["high"].tolist(), velas["low"].tolist(), velas["close"].tolist()
            ),
            esperado,
        )

    @pytest.mark.parametrize("periodo", [14, 20, 39])
    def test_atr_es_media_simple_no_wilder(self, velas, periodo):
        """Es la definición que usan las aprobadas; `iATR` daría otra cosa."""
        prev = velas["close"].shift(1)
        tr = pd.concat(
            [
                velas["high"] - velas["low"],
                (velas["high"] - prev).abs(),
                (velas["low"] - prev).abs(),
            ],
            axis=1,
        ).max(axis=1)
        esperado = tr.rolling(window=periodo, min_periods=periodo).mean()

        _igual(
            atr_simple(
                velas["high"].tolist(),
                velas["low"].tolist(),
                velas["close"].tolist(),
                periodo,
            ),
            esperado,
        )

    def test_wilder_daria_otro_numero(self, velas):
        """Deja constancia de por qué no se puede usar el indicador nativo."""
        periodo = 14
        simple = np.array(
            atr_simple(
                velas["high"].tolist(),
                velas["low"].tolist(),
                velas["close"].tolist(),
                periodo,
            )
        )
        prev = velas["close"].shift(1)
        tr = pd.concat(
            [
                velas["high"] - velas["low"],
                (velas["high"] - prev).abs(),
                (velas["low"] - prev).abs(),
            ],
            axis=1,
        ).max(axis=1)
        wilder = tr.ewm(alpha=1.0 / periodo, adjust=False).mean().to_numpy()

        ok = ~np.isnan(simple)
        assert not np.allclose(simple[ok], wilder[ok], rtol=1e-6)


class TestRsi:
    """El RSI(2) exacto de MEAN_sp500_4h_1e45ee09."""

    def _pandas(self, close: pd.Series, periodo: int = 2) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1.0 / periodo, min_periods=periodo).mean()
        avg_loss = loss.ewm(alpha=1.0 / periodo, min_periods=periodo).mean()
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    @pytest.mark.parametrize("periodo", [2, 14])
    def test_replica_a_la_estrategia_aprobada(self, serie, periodo):
        _igual(rsi_ewm(serie.tolist(), periodo), self._pandas(serie, periodo))

    def test_sin_perdidas_el_rsi_es_cien(self):
        """avg_loss = 0 hace rs infinito; pandas devuelve 100, no NaN."""
        subiendo = [float(x) for x in range(1, 30)]
        r = rsi_ewm(subiendo, 2)
        assert r[-1] == pytest.approx(100.0)

    def test_sin_ganancias_el_rsi_es_cero(self):
        bajando = [float(x) for x in range(30, 1, -1)]
        r = rsi_ewm(bajando, 2)
        assert r[-1] == pytest.approx(0.0)


class TestDonchian:
    """El canal exacto de SEGU_xauusd_4h_38e472ef: rolling().max().shift(1)."""

    def test_el_canal_no_incluye_la_barra_actual(self, velas):
        periodo = 20
        esperado = (
            velas["high"].rolling(window=periodo, min_periods=periodo).max().shift(1)
        )
        obtenido = rolling_max(velas["high"].tolist(), periodo)
        # El shift(1) del repo se expresa en MQL5 leyendo una barra más atrás.
        desplazado = [NAN] + obtenido[:-1]
        _igual(desplazado, esperado)
