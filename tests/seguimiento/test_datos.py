"""Anexar barras a un parquet sin tocar las que ya estaban."""
import numpy as np
import pandas as pd
import pytest

from team_agent.seguimiento.datos import anexar, anexar_parquet, huella, leer_manifiesto


def _barras(inicio: str, n: int, semilla: int = 0) -> pd.DataFrame:
    # Dos generadores: así el prefijo de precios Y de volumen es el mismo sea
    # cual sea `n`, que es lo que hace comparable "viejo" con "nuevo".
    rng, rng_vol = np.random.default_rng(semilla), np.random.default_rng(semilla + 1000)
    idx = pd.date_range(inicio, periods=n, freq="5min", name="timestamp")
    close = 100 + rng.standard_normal(n).cumsum()
    return pd.DataFrame({
        "open": close + 0.1, "high": close + 0.5, "low": close - 0.5, "close": close,
        "volume": rng_vol.integers(1, 500, n).astype("int64"),
    }, index=idx)


def test_anexa_solo_lo_posterior_a_la_ultima_barra():
    viejo = _barras("2026-04-20", 100)
    nuevo = _barras("2026-04-20", 130)             # misma semilla: solapa igual
    salida, informe = anexar(viejo, nuevo)
    assert len(salida) == 130
    assert salida.iloc[:100].equals(viejo)
    assert informe.anexadas == 30 and not informe.revisado
    assert informe.ultima_barra == nuevo.index[-1]


def test_detecta_una_revision_del_historico_en_el_solapamiento():
    viejo = _barras("2026-04-20", 300)
    nuevo = _barras("2026-04-20", 330)
    nuevo.iloc[50, nuevo.columns.get_loc("close")] += 1.0      # el proveedor "corrigió" una barra
    salida, informe = anexar(viejo, nuevo)
    assert informe.revisado
    assert informe.primera_revisada == viejo.index[50]
    # Aun así las barras viejas no se pisan.
    assert salida.iloc[:300].equals(viejo)


def test_un_ulp_de_diferencia_no_es_una_revision():
    """La descarga del terminal y el parquet difieren en el último bit de un float
    (2,2e-16 relativo medido en eurusd, gbpusd y usdcad) con el mismo precio impreso.
    Una comparación exacta lo leía como revisión del histórico y frenaba el anexado."""
    viejo = _barras("2026-04-20", 100)
    nuevo = _barras("2026-04-20", 130)
    col = nuevo.columns.get_loc("close")
    nuevo.iloc[50, col] = np.nextafter(nuevo.iloc[50, col], np.inf)
    assert nuevo.iloc[50, col] != viejo.iloc[50, col]      # el ruido existe
    salida, informe = anexar(viejo, nuevo)
    assert not informe.revisado and informe.anexadas == 30
    assert salida.iloc[:100].equals(viejo)


def test_una_diferencia_de_un_tick_sigue_siendo_una_revision():
    """Un tick de BTC a 100.000 es ~1e-7 relativo: cinco órdenes sobre la tolerancia."""
    viejo = _barras("2026-04-20", 300)
    nuevo = _barras("2026-04-20", 330)
    col = nuevo.columns.get_loc("close")
    nuevo.iloc[50, col] *= 1 + 1e-7
    _, informe = anexar(viejo, nuevo)
    assert informe.revisado and informe.primera_revisada == viejo.index[50]


def test_una_diferencia_solo_de_volumen_se_anota_pero_no_es_revision():
    viejo = _barras("2026-04-20", 100)
    nuevo = _barras("2026-04-20", 130)
    nuevo.iloc[50, nuevo.columns.get_loc("volume")] += 7
    _, informe = anexar(viejo, nuevo)
    assert not informe.revisado and informe.volumen_distinto == 1


def test_sin_solapamiento_no_se_puede_juzgar_y_falla():
    viejo = _barras("2026-04-20", 100)
    nuevo = _barras("2026-05-20", 30)
    with pytest.raises(ValueError, match="solap"):
        anexar(viejo, nuevo)


def test_conserva_dtypes_y_nombre_del_indice():
    viejo = _barras("2026-04-20", 100)
    nuevo = _barras("2026-04-20", 130)
    nuevo["volume"] = nuevo["volume"].astype("uint64")         # el terminal lo trae distinto
    nuevo.index.name = "time"
    salida, _ = anexar(viejo, nuevo)
    assert salida.dtypes.equals(viejo.dtypes)
    assert salida.index.name == "timestamp" and salida.index.dtype == viejo.index.dtype


def test_anexar_parquet_deja_el_prefijo_identico_y_actualiza_el_manifiesto(tmp_path):
    ruta = tmp_path / "eurusd.parquet"
    viejo = _barras("2026-04-20", 100)
    viejo.to_parquet(ruta)
    h0 = huella(viejo)
    informe = anexar_parquet(ruta, _barras("2026-04-20", 130))
    assert informe.anexadas == 30
    leido = pd.read_parquet(ruta)
    assert leido.iloc[:100].equals(viejo)
    m = leer_manifiesto(tmp_path)["eurusd"]
    assert m["filas_base"] == 100 and m["huella_base"] == h0
    assert m["filas"] == 130 and m["ultima_barra"] == leido.index[-1].isoformat()


def test_anexar_parquet_se_niega_si_alguien_reescribio_la_base(tmp_path):
    ruta = tmp_path / "eurusd.parquet"
    viejo = _barras("2026-04-20", 100)
    viejo.to_parquet(ruta)
    anexar_parquet(ruta, _barras("2026-04-20", 130))
    # Alguien re-ingesta el parquet desde un txt distinto: la base ya no es la misma.
    _barras("2026-04-20", 130, semilla=1).to_parquet(ruta)
    with pytest.raises(ValueError, match="huella"):
        anexar_parquet(ruta, _barras("2026-04-20", 160, semilla=1))


def test_anexar_parquet_con_revision_no_escribe_salvo_que_se_fuerce(tmp_path):
    ruta = tmp_path / "eurusd.parquet"
    viejo = _barras("2026-04-20", 300)
    viejo.to_parquet(ruta)
    nuevo = _barras("2026-04-20", 330)
    nuevo.iloc[10, nuevo.columns.get_loc("high")] += 3
    informe = anexar_parquet(ruta, nuevo)
    assert informe.revisado and informe.anexadas == 0
    assert len(pd.read_parquet(ruta)) == 300
    informe = anexar_parquet(ruta, nuevo, anexar_aunque_revisado=True)
    assert informe.anexadas == 30 and len(pd.read_parquet(ruta)) == 330


# --- Revisiones recientes: el proveedor corrige las últimas barras (cripto 24/7) ---

def _revisar(df: pd.DataFrame, horas_antes_del_final: float, ultima: pd.Timestamp) -> None:
    ts = ultima - pd.Timedelta(minutes=round(horas_antes_del_final * 60))
    df.loc[ts, "close"] += 1.0


def test_revision_reciente_sin_barras_nuevas_se_acepta_y_queda_en_el_manifiesto(tmp_path):
    ruta = tmp_path / "ethusd.parquet"
    viejo = _barras("2026-04-20", 400)
    viejo.to_parquet(ruta)
    nuevo = viejo.copy()
    _revisar(nuevo, 0.75, viejo.index[-1])
    informe = anexar_parquet(ruta, nuevo)
    assert not informe.revisado and informe.revisadas_recientes
    assert informe.anexadas == 0 and informe.barras_revisadas == 1
    assert "revisión reciente aceptada" in informe.resumen()
    assert pd.read_parquet(ruta).equals(viejo)             # nunca se reescribe
    reg = leer_manifiesto(tmp_path)["ethusd"]["revisiones_recientes_aceptadas"]
    assert len(reg) == 1 and reg[0]["barras"] == 1
    assert reg[0]["primera"] == (viejo.index[-1] - pd.Timedelta(hours=0.75)).isoformat()
    assert "fecha" in reg[0]


def test_revision_reciente_con_barras_nuevas_anexa(tmp_path):
    ruta = tmp_path / "ethusd.parquet"
    viejo = _barras("2026-04-20", 400)
    viejo.to_parquet(ruta)
    nuevo = _barras("2026-04-20", 430)
    _revisar(nuevo, 11.5, viejo.index[-1])
    informe = anexar_parquet(ruta, nuevo)
    assert not informe.revisado and informe.revisadas_recientes and informe.anexadas == 30
    leido = pd.read_parquet(ruta)
    assert len(leido) == 430 and leido.iloc[:400].equals(viejo)
    assert "revisión reciente aceptada" in informe.resumen()
    assert len(leido) == leer_manifiesto(tmp_path)["ethusd"]["filas"]


def test_revision_de_13_horas_sigue_bloqueando(tmp_path):
    ruta = tmp_path / "ethusd.parquet"
    viejo = _barras("2026-04-20", 400)
    viejo.to_parquet(ruta)
    nuevo = _barras("2026-04-20", 430)
    _revisar(nuevo, 13, viejo.index[-1])
    informe = anexar_parquet(ruta, nuevo)
    assert informe.revisado and not informe.revisadas_recientes and informe.anexadas == 0
    assert len(pd.read_parquet(ruta)) == 400


def test_revision_mixta_reciente_y_vieja_bloquea():
    viejo = _barras("2026-04-20", 400)
    nuevo = _barras("2026-04-20", 430)
    _revisar(nuevo, 1, viejo.index[-1])
    _revisar(nuevo, 20, viejo.index[-1])
    _, informe = anexar(viejo, nuevo)
    assert informe.revisado and not informe.revisadas_recientes and informe.barras_revisadas == 2


def test_la_regla_es_por_antiguedad_no_por_simbolo(tmp_path):
    ruta = tmp_path / "eurusd.parquet"
    viejo = _barras("2026-04-20", 400)
    viejo.to_parquet(ruta)
    nuevo = viejo.copy()
    _revisar(nuevo, 2, viejo.index[-1])
    informe = anexar_parquet(ruta, nuevo)
    assert not informe.revisado and informe.revisadas_recientes


def test_el_registro_de_revisiones_recientes_guarda_las_ultimas_20(tmp_path):
    ruta = tmp_path / "ethusd.parquet"
    viejo = _barras("2026-04-20", 400)
    viejo.to_parquet(ruta)
    for i in range(25):
        nuevo = viejo.copy()
        _revisar(nuevo, i * 5 / 60, viejo.index[-1])
        anexar_parquet(ruta, nuevo)
    reg = leer_manifiesto(tmp_path)["ethusd"]["revisiones_recientes_aceptadas"]
    assert len(reg) == 20
    assert reg[-1]["primera"] == (viejo.index[-1] - pd.Timedelta(minutes=24 * 5)).isoformat()
    assert pd.read_parquet(ruta).equals(viejo)
