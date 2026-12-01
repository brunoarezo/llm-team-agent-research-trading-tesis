import pandas as pd
import pytest

from team_agent.seguimiento import actualizar
from team_agent.seguimiento.actualizar import actualizar_simbolo


def _barras(inicio: str, n: int, cierre: float = 1.0) -> pd.DataFrame:
    idx = pd.date_range(inicio, periods=n, freq="5min").astype("datetime64[us]")
    idx.name = "timestamp"
    return pd.DataFrame(
        {"open": cierre, "high": cierre + 0.1, "low": cierre - 0.1, "close": cierre,
         "volume": range(10, 10 + n)}, index=idx,
    ).astype({"open": "float64", "high": "float64", "low": "float64",
              "close": "float64", "volume": "int64"})


def test_primera_carga_escribe_el_parquet_sin_la_ultima_barra(tmp_path):
    pedidas = _barras("2026-01-05 00:00", 10)
    resultado = actualizar_simbolo(None, "btcusd", tmp_path, pedir=lambda t, s, d: pedidas)

    assert resultado.accion == "primera_carga"
    leido = pd.read_parquet(tmp_path / "btcusd.parquet")
    # La última barra puede estar en formación y no se guarda.
    assert len(leido) == 9 and leido.index[-1] == pedidas.index[-2]
    assert str(leido.index.dtype) == "datetime64[us]" and leido.index.name == "timestamp"
    assert leido["volume"].dtype == "int64"


def test_primera_carga_vacia_falla_en_vez_de_escribir_nada(tmp_path):
    with pytest.raises(RuntimeError, match="btcusd"):
        actualizar_simbolo(None, "btcusd", tmp_path, pedir=lambda t, s, d: _barras("2026-01-05", 0))
    assert not (tmp_path / "btcusd.parquet").exists()


def test_anexa_a_un_parquet_existente_sin_tocar_el_prefijo(tmp_path):
    base = _barras("2026-01-05 00:00", 100)
    base.to_parquet(tmp_path / "eurusd.parquet")
    # Lo que devolvería el terminal: solapamiento (idéntico) + 20 barras nuevas + 1 en formación.
    pedidas = _barras("2026-01-05 00:00", 121)
    resultado = actualizar_simbolo(None, "eurusd", tmp_path, pedir=lambda t, s, d: pedidas)

    assert resultado.accion == "anexado" and resultado.barras == 20
    leido = pd.read_parquet(tmp_path / "eurusd.parquet")
    assert len(leido) == 120
    assert leido.iloc[:100].equals(base)


def test_si_el_proveedor_revisó_el_historico_no_anexa(tmp_path):
    base = _barras("2026-01-05 00:00", 300)
    base.to_parquet(tmp_path / "eurusd.parquet")
    pedidas = _barras("2026-01-05 00:00", 321)
    pedidas.loc[pedidas.index[50], "close"] = 9.9  # una barra de hace ~21 h cambió

    resultado = actualizar_simbolo(None, "eurusd", tmp_path, pedir=lambda t, s, d: pedidas)

    assert resultado.accion == "revisado" and resultado.barras == 0
    assert pd.read_parquet(tmp_path / "eurusd.parquet").equals(base)


def test_sin_novedad_cuando_no_hay_barras_posteriores(tmp_path):
    base = _barras("2026-01-05 00:00", 100)
    base.to_parquet(tmp_path / "eurusd.parquet")
    resultado = actualizar_simbolo(None, "eurusd", tmp_path,
                                   pedir=lambda t, s, d: _barras("2026-01-05 00:00", 101))
    assert resultado.accion == "sin_novedad" and resultado.barras == 0


def test_los_simbolos_objetivo_incluyen_universo_y_ampliacion_sin_repetir():
    objetivo = actualizar.simbolos_objetivo()
    assert len(objetivo) == len(set(objetivo))
    assert {"eurusd", "sp500", "btcusd", "nvda", "us30", "uk100"} <= set(objetivo)


def test_forzar_anexa_pese_a_la_revision_y_deja_el_prefijo_identico(tmp_path):
    """Una barra revisada más vieja que la ventana de revisión reciente: sin forzar el
    anexado se niega para siempre; forzado, el prefijo queda intacto."""
    base = _barras("2026-01-05 00:00", 300)
    base.to_parquet(tmp_path / "xagusd.parquet")
    pedidas = _barras("2026-01-05 00:00", 321)
    pedidas.loc[pedidas.index[50], "close"] = 9.9          # una barra de hace ~21 h cambió

    resultado = actualizar_simbolo(None, "xagusd", tmp_path, pedir=lambda t, s, d: pedidas, forzar=True)

    assert resultado.accion == "anexado_forzado" and resultado.barras == 20
    leido = pd.read_parquet(tmp_path / "xagusd.parquet")
    assert len(leido) == 320 and leido.iloc[:300].equals(base)


def test_revision_de_la_ultima_hora_se_acepta_y_lo_dice(tmp_path):
    """ethusd: el proveedor corrige una barra de hace ~45 min. Se conserva la guardada,
    se anexa lo nuevo y el detalle lo cuenta (sin «!!»)."""
    base = _barras("2026-01-05 00:00", 300)
    base.to_parquet(tmp_path / "ethusd.parquet")
    pedidas = _barras("2026-01-05 00:00", 321)
    pedidas.loc[pedidas.index[290], "close"] = 9.9
    resultado = actualizar_simbolo(None, "ethusd", tmp_path, pedir=lambda t, s, d: pedidas)
    assert resultado.accion == "anexado" and resultado.barras == 20
    assert "revisión reciente aceptada: 1 barras" in resultado.detalle
    assert pd.read_parquet(tmp_path / "ethusd.parquet").iloc[:300].equals(base)

    sin_nuevas = _barras("2026-01-05 00:00", 301)
    sin_nuevas.loc[sin_nuevas.index[290], "close"] = 9.9
    resultado = actualizar_simbolo(None, "ethusd", tmp_path, pedir=lambda t, s, d: sin_nuevas)
    assert resultado.accion == "sin_novedad" and "revisión reciente aceptada" in resultado.detalle


def test_forzar_no_cambia_nada_si_no_hay_revision(tmp_path):
    base = _barras("2026-01-05 00:00", 100)
    base.to_parquet(tmp_path / "eurusd.parquet")
    resultado = actualizar_simbolo(None, "eurusd", tmp_path,
                                   pedir=lambda t, s, d: _barras("2026-01-05 00:00", 121), forzar=True)
    assert resultado.accion == "anexado" and resultado.barras == 20


def test_la_bandera_de_forzar_exige_nombrar_los_simbolos(capsys):
    """Forzar el anexado de TODO el universo por accidente sería el error caro."""
    assert actualizar.main(["--terminal", "cualquiera", "--anexar-aunque-revisado"]) == 2
    assert "--solo" in capsys.readouterr().out
