import pandas as pd
import pytest

from team_agent.analysis import referencia_curva
from team_agent.analysis.referencia_curva import curva_de_referencia


def _ohlcv(precios: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2022-06-01", periods=len(precios), freq="1h")
    return pd.DataFrame({"close": precios}, index=idx)


def test_arranca_en_uno(monkeypatch):
    """Rebasada, para poder compararla con la equity de la estrategia."""
    monkeypatch.setattr(referencia_curva, "load",
                        lambda *a, **k: _ohlcv([200.0, 210.0, 190.0]))
    c = curva_de_referencia("xauusd", "1h", "2022-06-01", "2022-06-02")
    assert c.iloc[0] == 1.0


def test_el_retorno_total_es_el_del_precio(monkeypatch):
    """Ata la serie nueva al escalar `retorno_referencia` que ya se guardaba."""
    monkeypatch.setattr(referencia_curva, "load",
                        lambda *a, **k: _ohlcv([100.0, 120.0, 150.0]))
    c = curva_de_referencia("xauusd", "1h", "2022-06-01", "2022-06-02")
    assert c.iloc[-1] - 1 == pytest.approx(0.5)


def test_un_par_no_admite_comprar_y_mantener(monkeypatch):
    """'Mantener eurjpy-gbpjpy' no significa nada: no se inventa un compuesto."""
    monkeypatch.setattr(referencia_curva, "load",
                        lambda *a, **k: _ohlcv([1.0, 2.0]))
    assert curva_de_referencia("eurjpy-gbpjpy", "1h", "2022-06-01", "2022-06-02").empty


def test_un_instrumento_sin_datos_da_serie_vacia(monkeypatch):
    """No es un error: la curva se dibuja sin referencia y se dice por qué."""
    def _falla(*a, **k):
        raise FileNotFoundError("sin datos ingestados")
    monkeypatch.setattr(referencia_curva, "load", _falla)
    assert curva_de_referencia("noexiste", "1h", "2022-06-01", "2022-06-02").empty


def test_una_ventana_sin_barras_da_serie_vacia(monkeypatch):
    monkeypatch.setattr(referencia_curva, "load",
                        lambda *a, **k: pd.DataFrame({"close": []}))
    assert curva_de_referencia("xauusd", "1h", "2030-01-01", "2030-01-02").empty


def test_recorta_a_la_ventana_pedida(monkeypatch):
    """`load` respeta el suelo del universo, así que puede devolver de más."""
    monkeypatch.setattr(referencia_curva, "load",
                        lambda *a, **k: _ohlcv([1.0, 2.0, 3.0, 4.0, 5.0]))
    c = curva_de_referencia("xauusd", "1h", "2022-06-01T01:00", "2022-06-01T03:00")
    assert len(c) == 3
    assert c.iloc[0] == 1.0        # rebasada DENTRO de la ventana, no antes
