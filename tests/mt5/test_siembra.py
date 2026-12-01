"""La siembra del símbolo personalizado.

La etapa 1 entera descansa en un supuesto: que MT5, al agregar las barras M1
que le damos, reconstruye exactamente las barras del repo. Si no lo hace, la
divergencia no es del port y el bucle de iteración perseguiría un fantasma.

El test central es el de ida y vuelta: expandir a M1 y re-agregar tiene que
devolver la barra original, campo por campo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.mt5.siembra import (
    ESPACIADO_M1,
    escribir_csv,
    especificacion,
    expandir_a_m1,
    leer_csv,
)

_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def _barras(n: int = 60, freq: str = "4h", semilla: int = 3) -> pd.DataFrame:
    """OHLCV coherente: high es el máximo real y low el mínimo real."""
    rng = np.random.default_rng(semilla)
    # El parquet real trae el índice nombrado así; el helper lo imita para que
    # los tests no pasen por una diferencia que en producción no existe.
    idx = pd.date_range("2020-01-01", periods=n, freq=freq, name="timestamp")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    open_ = np.r_[100.0, close[:-1]]
    alto = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.002, n)))
    bajo = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.002, n)))
    return pd.DataFrame(
        {"open": open_, "high": alto, "low": bajo, "close": close,
         "volume": rng.integers(100, 999, n).astype(float)},
        index=idx,
    )


class TestIdaYVuelta:
    """Lo que MT5 va a hacer con las M1, hecho aquí con pandas."""

    @pytest.mark.parametrize("freq", ["15min", "30min", "1h", "2h", "4h"])
    def test_reagregar_las_m1_devuelve_la_barra_original(self, freq):
        original = _barras(freq=freq)
        m1 = expandir_a_m1(original, freq)

        reconstruido = m1.resample(freq, label="left", closed="left").agg(_AGG).dropna()

        pd.testing.assert_frame_equal(
            reconstruido[["open", "high", "low", "close"]],
            original[["open", "high", "low", "close"]],
            check_freq=False,
        )

    def test_el_volumen_se_conserva(self):
        original = _barras()
        m1 = expandir_a_m1(original, "4h")
        assert m1["volume"].sum() == pytest.approx(original["volume"].sum())

    def test_cada_barra_produce_las_mismas_m1(self):
        original = _barras(n=10)
        m1 = expandir_a_m1(original, "4h")
        assert len(m1) == len(original) * ESPACIADO_M1

    def test_las_m1_caen_dentro_de_su_barra(self):
        """Si se desbordan, MT5 las atribuye a la barra siguiente."""
        original = _barras(n=10, freq="15min")
        m1 = expandir_a_m1(original, "15min")

        for marca in original.index:
            dentro = m1.loc[marca : marca + pd.Timedelta("14min")]
            assert len(dentro) == ESPACIADO_M1


class TestCoherenciaOHLC:
    """Una M1 con high < close haría que MT5 rechace la barra."""

    def test_cada_m1_tiene_high_maximo_y_low_minimo(self):
        m1 = expandir_a_m1(_barras(), "4h")
        assert (m1["high"] >= m1[["open", "close"]].max(axis=1)).all()
        assert (m1["low"] <= m1[["open", "close"]].min(axis=1)).all()
        assert (m1["high"] >= m1["low"]).all()

    def test_barra_plana_no_rompe(self):
        """Una barra sin recorrido es legítima y no debe generar M1 inválidas."""
        idx = pd.date_range("2020-01-01", periods=3, freq="4h", name="timestamp")
        plana = pd.DataFrame(
            {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 5.0},
            index=idx,
        )
        m1 = expandir_a_m1(plana, "4h")
        assert (m1["high"] >= m1["low"]).all()
        reconstruido = m1.resample("4h", label="left", closed="left").agg(_AGG).dropna()
        assert (reconstruido["close"] == 100.0).all()


class TestHuecos:
    """El remuestreo del repo hace dropna(): el índice real tiene huecos.

    Sembrar barras inventadas donde el repo no tiene ninguna daría a MT5 precios
    que nunca se negociaron.
    """

    def test_no_rellena_los_periodos_ausentes(self):
        original = _barras(n=20, freq="4h")
        con_hueco = original.drop(original.index[5:9])

        m1 = expandir_a_m1(con_hueco, "4h")

        for ausente in original.index[5:9]:
            assert m1.loc[ausente : ausente + pd.Timedelta("3h59min")].empty
        assert len(m1) == len(con_hueco) * ESPACIADO_M1


class TestCSV:
    def test_ida_y_vuelta_por_disco(self, tmp_path):
        m1 = expandir_a_m1(_barras(n=20), "4h")
        destino = tmp_path / "xauusd_4h.csv"

        escribir_csv(m1, destino)
        vuelta = leer_csv(destino)

        pd.testing.assert_frame_equal(vuelta, m1, check_freq=False)

    def test_el_csv_no_lleva_notacion_cientifica(self, tmp_path):
        """MQL5 parsea con StringToDouble; 1e-05 se lee como 1."""
        idx = pd.date_range("2020-01-01", periods=2, freq="4h", name="timestamp")
        diminuto = pd.DataFrame(
            {"open": 0.0000123, "high": 0.0000124, "low": 0.0000122,
             "close": 0.0000123, "volume": 1.0},
            index=idx,
        )
        destino = tmp_path / "x.csv"
        escribir_csv(expandir_a_m1(diminuto, "4h"), destino)

        texto = destino.read_text(encoding="ascii")
        assert "e-" not in texto.lower()


class TestEspecificacion:
    def test_los_digitos_salen_del_precio_y_no_de_una_tabla(self):
        """Una tabla por instrumento se desincroniza en silencio."""
        assert especificacion("usdjpy", _barras())["digits"] >= 2

    @pytest.mark.parametrize("symbol", ["eurusd", "xauusd", "sp500"])
    def test_spread_y_comision_en_cero(self, symbol):
        """El coste se aplica después, en Python (decisions/0059)."""
        spec = especificacion(symbol, _barras())
        assert spec["spread"] == 0
        assert spec["commission"] == 0
