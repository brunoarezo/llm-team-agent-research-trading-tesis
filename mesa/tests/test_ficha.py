"""La ficha se calcula solo con el tramo de ajuste y sin correr ningún backtest."""
import numpy as np
import pandas as pd
import pytest

from mesa.ficha import FichaInstrumento, ficha_instrumento


class SplitSoloAjuste:
    def __init__(self, df):
        self.in_sample = df

    @property
    def out_of_sample(self):
        raise AssertionError("la ficha tocó el tramo de evaluación")


class Proveedor:
    def __init__(self, df):
        self._s = SplitSoloAjuste(df)
        self.pedidos = []

    def get(self, symbol, timeframe):
        self.pedidos.append((symbol, timeframe))
        return self._s


@pytest.fixture
def df():
    idx = pd.date_range("2018-01-01", periods=24 * 365 * 2, freq="1h")
    idx = idx[idx.hour != 0]  # ninguna barra a medianoche
    close = 100 + np.cumsum(np.random.default_rng(0).normal(0, 0.1, len(idx)))
    return pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.2,
                         "close": close, "volume": np.ones(len(idx))}, index=idx)


def test_calcula_desde_el_tramo_de_ajuste(df):
    p = Proveedor(df)
    f = ficha_instrumento(p, "XAUUSD", "1h")
    assert isinstance(f, FichaInstrumento)
    assert p.pedidos == [("xauusd", "1h")]
    assert f.symbol == "xauusd" and f.timeframe == "1h"
    assert f.barras_en_el_tramo_de_ajuste == len(df)
    assert 1.9 < f.anios_en_el_tramo_de_ajuste < 2.1
    assert 8000 < f.barras_por_anio < 8500
    assert f.fraccion_de_barras_a_medianoche == 0.0
    assert 0 not in f.horas_con_barras and 12 in f.horas_con_barras
    assert f.volatilidad_anualizada > 0
    assert f.tiene_volumen is True


def test_no_admite_campos_extra():
    with pytest.raises(Exception):
        FichaInstrumento(symbol="x", timeframe="1h", barras_por_anio=1,
                         barras_en_el_tramo_de_ajuste=1, anios_en_el_tramo_de_ajuste=1.0,
                         horas_con_barras=[1], fraccion_de_barras_a_medianoche=0.0,
                         volatilidad_anualizada=0.1, movimiento_medio_por_barra=0.001,
                         tiene_volumen=True, coste_ida_y_vuelta_bps=1.5,
                         coste_en_movimientos_de_barra=1.5, nota="", sharpe_oos=1.0)


def test_lleva_el_coste_del_instrumento(df):
    from team_agent.config.costs import cost_for

    f = ficha_instrumento(Proveedor(df), "XAUUSD", "1h")
    assert f.coste_ida_y_vuelta_bps == pytest.approx(cost_for("xauusd").round_trip_bps)
    # Cuántos movimientos medios de barra hace falta ganar solo para pagarlo.
    esperado = (f.coste_ida_y_vuelta_bps / 1e4) / f.movimiento_medio_por_barra
    assert f.coste_en_movimientos_de_barra == pytest.approx(round(esperado, 2), abs=0.01)


def test_el_coste_se_lee_de_costs_y_no_a_mano(df, monkeypatch):
    from team_agent.config import costs

    monkeypatch.setitem(costs.COSTS, "xauusd", costs._c(9.0, 1.0))
    f = ficha_instrumento(Proveedor(df), "xauusd", "1h")
    assert f.coste_ida_y_vuelta_bps == pytest.approx(20.0)
