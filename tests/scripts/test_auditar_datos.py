import pandas as pd

from team_agent.scripts.auditar_datos import duplicadas, huella_serie, medir


def _df(cierres, volumen, inicio="2026-01-05 00:00"):
    idx = pd.date_range(inicio, periods=len(cierres), freq="5min").astype("datetime64[us]")
    idx.name = "timestamp"
    c = pd.Series(cierres, index=idx, dtype="float64")
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": volumen}, index=idx)


def test_medir_cuenta_volumen_planas_y_rango():
    df = _df([1.0, 2.0, 3.0, 4.0], [5, 0, 7, 9])
    m = medir(df)
    assert m["filas"] == 4
    assert m["pct_volumen"] == 75.0
    assert m["valores_volumen"] == 4
    assert m["inicio"] == df.index[0] and m["fin"] == df.index[-1]


def test_medir_detecta_barras_planas_sin_volumen():
    idx = pd.date_range("2026-01-05", periods=2, freq="5min")
    df = pd.DataFrame({"open": [1.0, 1.0], "high": [1.0, 2.0], "low": [1.0, 0.5],
                       "close": [1.0, 1.5], "volume": [0, 3]}, index=idx)
    assert medir(df)["pct_planas"] == 50.0


def test_medir_reporta_el_hueco_mas_largo_en_dias():
    a = _df([1.0, 2.0], [1, 1], "2026-01-05 00:00")
    b = _df([3.0, 4.0], [1, 1], "2026-01-15 00:00")
    m = medir(pd.concat([a, b]))
    assert 9.9 < m["hueco_max_dias"] < 10.1


def test_duplicadas_encuentra_dos_series_identicas():
    x = _df([1.0, 2.0, 3.0], [1, 1, 1])
    y = _df([9.0, 8.0, 7.0], [1, 1, 1])
    huellas = {"a": huella_serie(x), "b": huella_serie(x.copy()), "c": huella_serie(y)}
    assert duplicadas(huellas) == [("a", "b")]


def _parquet(carpeta, simbolo, inicio, n=300, volumen=None, base=1.0):
    """Parquet sintético con el esquema real: índice `timestamp` datetime64[us], OHLC float, volume int64."""
    df = _df([base + k * 0.01 for k in range(n)], volumen if volumen is not None else list(range(1, n + 1)),
             inicio)
    df["volume"] = df["volume"].astype("int64")
    df.to_parquet(carpeta / f"{simbolo}.parquet")


def _auditar(tmp_path):
    from team_agent.scripts.auditar_datos import main
    return main(["--carpeta", str(tmp_path), "--solo", "aaa", "bbb"])


def test_main_devuelve_0_con_datos_sanos(tmp_path, capsys):
    _parquet(tmp_path, "aaa", "2026-01-05 00:00", base=1.0)
    _parquet(tmp_path, "bbb", "2026-01-05 00:00", base=50.0)
    assert _auditar(tmp_path) == 0
    assert "!!" not in capsys.readouterr().out


def test_main_devuelve_1_con_poco_volumen(tmp_path, capsys):
    _parquet(tmp_path, "aaa", "2026-01-05 00:00", base=1.0)
    _parquet(tmp_path, "bbb", "2026-01-05 00:00", base=50.0, volumen=[1] * 300)   # 1 solo valor distinto
    assert _auditar(tmp_path) == 1
    assert "!!" in capsys.readouterr().out


def test_main_devuelve_1_si_la_mayoria_de_barras_no_tiene_volumen(tmp_path, capsys):
    _parquet(tmp_path, "aaa", "2026-01-05 00:00", base=1.0)
    _parquet(tmp_path, "bbb", "2026-01-05 00:00", base=50.0, volumen=[0] * 100 + list(range(1, 201)))
    assert _auditar(tmp_path) == 1
    assert "!!" in capsys.readouterr().out


def test_main_avisa_de_una_serie_que_termina_mas_de_siete_dias_antes(tmp_path, capsys):
    _parquet(tmp_path, "aaa", "2026-01-05 00:00", n=3000, base=1.0)      # llega al ~2026-01-15
    _parquet(tmp_path, "bbb", "2025-12-01 00:00", n=300, base=50.0)      # termina el 2025-12-02
    assert _auditar(tmp_path) == 1
    salida = capsys.readouterr().out
    assert any(l.startswith("!!") and "bbb" in l for l in salida.splitlines())
    assert not any(l.startswith("!!") and "aaa" in l for l in salida.splitlines())
