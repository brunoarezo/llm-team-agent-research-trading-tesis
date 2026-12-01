"""Mismo código, mismos parámetros, serie más larga: mismos retornos viejos y nuevos al final."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.code_contract import compile_strategy
from team_agent.backtesting.engine import run_backtest
from team_agent.seguimiento.reejecucion import (
    Aprobada, guardar, reejecutar, ruta_serie, serie_vigente,
)

CODIGO = '''
import pandas as pd

PARAM_SPACE = {"rapida": (3, 10, "int"), "lenta": (12, 40, "int")}


def indicators(df, rapida, lenta):
    return pd.DataFrame({"rapida": df["close"].rolling(rapida).mean(),
                         "lenta": df["close"].rolling(lenta).mean()})


def generate_signals(df, rapida, lenta):
    ind = indicators(df, rapida, lenta)
    arriba = ind["rapida"] > ind["lenta"]
    entradas = arriba & ~arriba.shift(1, fill_value=False)
    salidas = ~arriba & arriba.shift(1, fill_value=False)
    return entradas, salidas
'''
PARAMS = {"rapida": 5, "lenta": 20}


def _ohlcv(n: int, inicio="2022-03-28", semilla=0) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    idx = pd.date_range(inicio, periods=n, freq="1h", name="timestamp")
    close = 100 + rng.standard_normal(n).cumsum()
    return pd.DataFrame({"open": close + rng.normal(0, 0.05, n), "high": close + 0.3,
                         "low": close - 0.3, "close": close, "volume": 100}, index=idx)


def _original(df: pd.DataFrame) -> pd.Series:
    m = compile_strategy(CODIGO)
    ent, sal = m.generate_signals(df, **PARAMS)
    return run_backtest(df, ent, sal, "eurusd", "1h").portfolio.returns().rename("return")


@pytest.fixture
def escenario(tmp_path):
    largo = _ohlcv(1200)                      # 50 días de barras de 1h
    corto = largo.iloc[:800]                  # lo que había al aprobar
    a = Aprobada(id="X_eurusd_1h_00000000", simbolo="eurusd", timeframe="1h", params=PARAMS,
                 codigo=CODIGO, fuente="broker", base=tmp_path, stop_atr=None,
                 retornos_originales=_original(corto))
    cargar = lambda symbol, timeframe, source: largo       # noqa: E731
    return a, largo, cargar


def test_el_prefijo_es_identico_y_hay_barras_nuevas(escenario):
    a, largo, cargar = escenario
    r = reejecutar(a, corte=largo.index[-1] + pd.Timedelta(hours=1), cargar=cargar)
    assert r.veredicto == "identica" and r.se_guarda
    assert r.barras_nuevas == 400
    pd.testing.assert_series_equal(r.retornos.loc[a.retornos_originales.index],
                                   a.retornos_originales, check_names=False)


def test_empieza_exactamente_en_la_primera_barra_original_aunque_haya_datos_antes(escenario):
    a, largo, cargar = escenario
    con_historia = pd.concat([_ohlcv(300, inicio="2022-03-15"), largo])
    con_historia = con_historia[~con_historia.index.duplicated()]
    r = reejecutar(a, corte=largo.index[-1] + pd.Timedelta(hours=1),
                   cargar=lambda *_, **__: con_historia)
    assert r.retornos.index[0] == a.inicio
    assert r.veredicto == "identica"


def test_el_corte_deja_fuera_las_barras_de_la_semana_incompleta(escenario):
    a, largo, cargar = escenario
    corte = largo.index[1000]
    r = reejecutar(a, corte=corte, cargar=cargar)
    assert r.retornos.index[-1] < corte and r.barras_nuevas == 200


def test_un_cambio_del_motor_se_detecta_como_distinta_y_no_se_guarda(escenario):
    a, largo, cargar = escenario
    a.params = {"rapida": 6, "lenta": 20}      # equivale a "otro código": cambia el prefijo
    r = reejecutar(a, corte=largo.index[-1] + pd.Timedelta(hours=1), cargar=cargar)
    assert r.veredicto == "distinta" and not r.se_guarda and r.retornos is None
    assert r.primera_diferencia is not None
    with pytest.raises(ValueError):
        guardar(a, r)


def test_si_solo_cambia_la_ultima_barra_original_se_guarda_con_aviso(escenario):
    a, largo, cargar = escenario
    orig = a.retornos_originales.copy()
    orig.iloc[-1] += 1e-3                      # la barra partida que cerró distinto
    a.retornos_originales = orig
    r = reejecutar(a, corte=largo.index[-1] + pd.Timedelta(hours=1), cargar=cargar)
    assert r.veredicto == "solo_ultima_barra" and r.se_guarda
    assert r.primera_diferencia == orig.index[-1]


def test_si_faltan_barras_originales_es_mas_corta(escenario):
    a, largo, cargar = escenario
    r = reejecutar(a, corte=largo.index[500], cargar=cargar)
    assert r.veredicto == "mas_corta" and not r.se_guarda


def test_guardar_escribe_la_serie_y_el_estado_y_la_vigente_la_prefiere(escenario):
    a, largo, cargar = escenario
    r = reejecutar(a, corte=largo.index[-1] + pd.Timedelta(hours=1), cargar=cargar)
    ruta = guardar(a, r)
    assert ruta == ruta_serie(a.base, a.id) and ruta.exists()
    estado = json.loads((ruta.parent / "estado.json").read_text("utf-8"))
    assert estado["veredicto"] == "identica" and estado["barras"] == 1200
    assert estado["inicio"] == a.inicio.isoformat()
    vigente = serie_vigente(a.base, a.id, "backtests/no/existe.parquet")
    assert len(vigente) == 1200


def test_sin_seguimiento_la_vigente_es_la_del_backtest(tmp_path):
    (tmp_path / "backtests" / "Y").mkdir(parents=True)
    pd.Series([0.1, 0.2], index=pd.date_range("2022-01-01", periods=2, freq="1h"), name="return") \
        .to_frame().to_parquet(tmp_path / "backtests" / "Y" / "outsample_returns.parquet")
    s = serie_vigente(tmp_path, "Y", "backtests\\Y\\outsample_returns.parquet")
    assert list(s) == [0.1, 0.2]
