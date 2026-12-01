import numpy as np
import pandas as pd
import pytest

from team_agent.analysis.precios_catalogo import ORIGEN, corte, precios_catalogo


def marco(n=10, paso="1h", inicio="2018-01-01 00:00"):
    idx = pd.date_range(inicio, periods=n, freq=paso)
    base = np.linspace(100, 110, n)
    return pd.DataFrame({"open": base, "high": base + 1, "low": base - 1,
                         "close": base + 0.5, "volume": np.arange(n) + 1.0}, index=idx)


def test_una_barra_por_precio_y_marcas_de_tiempo_en_minutos():
    d = precios_catalogo(marco(4), "eurusd", "1h")
    assert d["paso"] == "1h" and d["zona"] == "broker" and d["simbolo"] == "eurusd"
    assert d["origen"] == ORIGEN.isoformat()
    assert d["t0"] == 0
    assert d["dt"] == [0, 60, 60, 60]
    assert len(d["o"]) == len(d["h"]) == len(d["l"]) == len(d["c"]) == len(d["v"]) == 4


def test_un_hueco_de_fin_de_semana_queda_en_dt():
    idx = pd.DatetimeIndex(["2018-01-05 21:00", "2018-01-05 22:00", "2018-01-07 22:00"])
    df = marco(3).set_axis(idx)
    d = precios_catalogo(df, "eurusd", "1h")
    assert d["dt"] == [0, 60, 2 * 24 * 60]
    assert d["t0"] == 4 * 24 * 60 + 21 * 60


def test_el_corte_replica_split_is_oos_de_la_tesis():
    assert corte(1000) == (500, 510)
    assert corte(101) == (50, 51)
    with pytest.raises(ValueError):
        corte(1)


def test_el_corte_viaja_en_el_archivo():
    d = precios_catalogo(marco(200), "eurusd", "1h")
    assert d["corte"] == {"is_fin": 100, "oos_inicio": 102}


@pytest.mark.parametrize("cambio", ["nan", "cero", "duplicado", "desordenado", "antes_del_origen", "vacio", "paso"])
def test_datos_invalidos_fallan_con_una_frase(cambio):
    df, paso = marco(6), "1h"
    if cambio == "nan":
        df.iloc[2, 0] = np.nan
    elif cambio == "cero":
        df.iloc[2, 3] = 0.0
    elif cambio == "duplicado":
        df = df.set_axis(df.index[:1].append(df.index[:1]).append(df.index[2:]))
    elif cambio == "desordenado":
        df = df.iloc[::-1]
    elif cambio == "antes_del_origen":
        df = marco(6, inicio="2017-12-31 20:00")
    elif cambio == "vacio":
        df = df.iloc[:0]
    elif cambio == "paso":
        paso = "5min"
    with pytest.raises(ValueError):
        precios_catalogo(df, "eurusd", paso)


def _registro(tmp_path, hasta, faltan=()):
    """Un `splits_congelados.json` con todo el universo congelado en la barra `hasta`."""
    import json
    from team_agent.analysis.precios_catalogo import PASOS
    from team_agent.config.universe import UNIVERSE
    ruta = tmp_path / "splits_congelados.json"
    ruta.write_text(json.dumps({f"{i.symbol}_{p}@broker": {"hasta": hasta.isoformat()}
                                for i in UNIVERSE for p in PASOS if f"{i.symbol}_{p}" not in faltan}), "utf-8")
    return ruta


def test_exportar_precios_escribe_un_archivo_por_instrumento_y_paso(monkeypatch, tmp_path):
    import team_agent.data.market_data as md
    from team_agent.analysis.precios_catalogo import PASOS, exportar_precios
    from team_agent.config.universe import UNIVERSE

    monkeypatch.setattr(md, "load", lambda simbolo, paso, **k: marco(200))
    escritos = []
    n = exportar_precios(tmp_path, lambda destino, ruta, dato: escritos.append(ruta),
                         ruta_congelados=_registro(tmp_path, marco(200).index[149]))
    assert n == len(UNIVERSE) * len(PASOS) == len(escritos)
    assert "precios/eurusd_1h.json" in escritos and "precios/xtiusd_30min.json" in escritos
    assert not any("15min" in ruta for ruta in escritos)


def test_el_volumen_entra_como_entero():
    d = precios_catalogo(marco(3), "eurusd", "1h")
    assert d["v"] == [1, 2, 3] and all(isinstance(x, int) for x in d["v"])


def test_el_corte_es_el_congelado_aunque_la_serie_haya_crecido():
    # decisions/0166: el Builder parte igual que SplitProvider con el corte congelado (decisions/0137), el mismo
    # que usan todas las estrategias minadas después de él: recortar a la barra congelada y partir ese prefijo.
    from team_agent.config.settings import EMBARGO_FRACTION
    from team_agent.config.universe import IS_FRACTION
    from team_agent.backtesting.walk_forward import split_is_oos

    d = marco(300, paso="1h")
    hasta = d.index[199]
    dato = precios_catalogo(d, "eurusd", "1h", hasta=hasta)
    split = split_is_oos(d.loc[:hasta], IS_FRACTION, int(200 * EMBARGO_FRACTION))
    assert dato["corte"] == {"is_fin": len(split.in_sample), "oos_inicio": d.index.get_loc(split.out_of_sample.index[0]),
                             "hasta": hasta.isoformat()}
    assert len(dato["c"]) == 300      # los precios llegan hasta hoy; solo el corte queda donde se congeló


def test_si_la_barra_congelada_ya_no_esta_es_un_error():
    d = marco(300, paso="1h")
    with pytest.raises(ValueError, match="revisó el histórico"):
        precios_catalogo(d.drop(d.index[199]), "eurusd", "1h", hasta=d.index[199])


def test_un_precio_sin_corte_congelado_es_un_error(monkeypatch, tmp_path):
    import team_agent.data.market_data as md
    from team_agent.analysis.precios_catalogo import exportar_precios

    monkeypatch.setattr(md, "load", lambda simbolo, paso, **k: marco(200))
    with pytest.raises(ValueError, match="no tiene corte congelado"):
        exportar_precios(tmp_path, lambda *a: None, omitidas=[],
                         ruta_congelados=_registro(tmp_path, marco(200).index[149], faltan={"nvda_2h"}))


def test_un_instrumento_nuevo_con_datos_malos_se_omite_y_no_frena_el_resto(monkeypatch, tmp_path):
    # La ampliación es best-effort: un tick con low = 0 en un instrumento nuevo no puede bloquear el ciclo semanal.
    import team_agent.data.market_data as md
    from team_agent.analysis.precios_catalogo import PASOS, exportar_precios
    from team_agent.config.universe import UNIVERSE

    bueno = marco(200, paso="1h")
    malo = bueno.copy()
    malo.iloc[5, malo.columns.get_loc("low")] = 0.0
    nuevo = next(i.symbol for i in UNIVERSE if i.cohort == "ampliacion")
    monkeypatch.setattr(md, "load", lambda simbolo, paso, **k: malo if simbolo == nuevo else bueno)
    escritos, omitidas = {}, []
    n = exportar_precios(None, lambda destino, ruta, dato: escritos.__setitem__(ruta, dato), omitidas=omitidas,
                         ruta_congelados=_registro(tmp_path, bueno.index[149]))
    assert n == (len(UNIVERSE) - 1) * len(PASOS)
    assert sorted(o[0] for o in omitidas) == sorted(f"{nuevo}_{p}" for p in PASOS)
    assert not any(k.startswith(f"precios/{nuevo}_") for k in escritos)


def test_un_instrumento_original_con_datos_malos_sigue_siendo_un_error(monkeypatch, tmp_path):
    import team_agent.data.market_data as md
    from team_agent.analysis.precios_catalogo import exportar_precios

    malo = marco(200, paso="1h")
    malo.iloc[5, malo.columns.get_loc("low")] = 0.0
    monkeypatch.setattr(md, "load", lambda simbolo, paso, **k: malo)
    with pytest.raises(ValueError, match="no positivos"):
        exportar_precios(None, lambda *a: None, omitidas=[], ruta_congelados=_registro(tmp_path, malo.index[149]))
