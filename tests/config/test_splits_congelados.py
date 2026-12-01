"""Persistencia del corte IS/OOS por instrumento: se graba una vez y no se vuelve a mover (riesgo R1)."""
import json

import pandas as pd
import pytest

from team_agent.backtesting.walk_forward import split_is_oos
from team_agent.config import splits_congelados as SC


def marco(n: int, inicio="2018-01-01") -> pd.DataFrame:
    idx = pd.date_range(inicio, periods=n, freq="1h")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)


def test_sin_archivo_no_hay_nada_congelado(tmp_path):
    assert SC.hasta_congelado("eurusd", "1h", "broker", tmp_path / "no-existe.json") is None


def test_congelar_graba_las_cuatro_fechas_y_hasta_congelado_las_recupera(tmp_path):
    ruta = tmp_path / "splits.json"
    split = split_is_oos(marco(1000), 0.5, 10)
    SC.congelar("eurusd", "1h", "broker", split, ruta)
    datos = json.loads(ruta.read_text("utf-8"))
    entrada = datos["eurusd_1h@broker"]
    assert entrada["es_desde"] == split.in_sample.index[0].isoformat()
    assert entrada["es_hasta"] == split.in_sample.index[-1].isoformat()
    assert entrada["oos_desde"] == split.out_of_sample.index[0].isoformat()
    assert entrada["oos_hasta"] == split.out_of_sample.index[-1].isoformat()
    assert SC.hasta_congelado("eurusd", "1h", "broker", ruta) == split.out_of_sample.index[-1]


def test_congelar_es_idempotente_no_pisa_lo_ya_grabado(tmp_path):
    ruta = tmp_path / "splits.json"
    original = split_is_oos(marco(1000), 0.5, 10)
    SC.congelar("eurusd", "1h", "broker", original, ruta)
    otro = split_is_oos(marco(2000), 0.5, 20)  # como si hubiera crecido antes de congelar de nuevo
    SC.congelar("eurusd", "1h", "broker", otro, ruta)
    assert SC.hasta_congelado("eurusd", "1h", "broker", ruta) == original.out_of_sample.index[-1]


def test_cada_combinacion_de_simbolo_timeframe_y_fuente_es_independiente(tmp_path):
    ruta = tmp_path / "splits.json"
    a = split_is_oos(marco(1000), 0.5, 10)
    b = split_is_oos(marco(500, inicio="2020-01-01"), 0.5, 5)
    SC.congelar("eurusd", "1h", "broker", a, ruta)
    SC.congelar("eurusd", "4h", "broker", b, ruta)
    SC.congelar("gbpusd", "1h", "broker", b, ruta)
    SC.congelar("eurusd", "1h", "dukascopy", b, ruta)
    assert len(json.loads(ruta.read_text("utf-8"))) == 4
    assert SC.hasta_congelado("eurusd", "1h", "broker", ruta) == a.out_of_sample.index[-1]
    assert SC.hasta_congelado("eurusd", "4h", "broker", ruta) != SC.hasta_congelado("eurusd", "1h", "broker", ruta)


def test_un_archivo_con_entradas_ajenas_no_se_pierde_al_congelar_una_nueva(tmp_path):
    ruta = tmp_path / "splits.json"
    ruta.write_text(json.dumps({"btcusd_1h@broker": {"hasta": "2020-01-01T00:00:00"}}), "utf-8")
    SC.congelar("eurusd", "1h", "broker", split_is_oos(marco(1000), 0.5, 10), ruta)
    datos = json.loads(ruta.read_text("utf-8"))
    assert "btcusd_1h@broker" in datos and "eurusd_1h@broker" in datos
