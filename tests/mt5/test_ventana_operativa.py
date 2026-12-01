"""La ventana de datos y la ventana operativa son dos cosas distintas (decisions/0139).

`FromDate` manda desde dónde recorre el tester, y con eso calientan los indicadores del port. `InpDesde` manda
desde cuándo el arnés puede abrir. El lote del bróker las separa para correr solo el tramo nuevo sin cambiar el
calentamiento; en todo lo demás coinciden, y eso también se prueba."""
import pandas as pd
import pytest

from team_agent.mt5 import terminal, verificar

DESDE_DATOS = pd.Timestamp("2018-05-10")
CORTE = pd.Timestamp("2026-05-06 10:00")
HASTA = pd.Timestamp("2026-09-18")


class TerminalFalso:
    def __init__(self, comun):
        self.comun = comun


@pytest.fixture
def correr(tmp_path, monkeypatch):
    """Devuelve una función que corre `correr_etapa` contra un tester simulado y entrega el .ini que escribió."""
    monkeypatch.chdir(tmp_path)
    comun = tmp_path / "Common"
    comun.mkdir()
    escritos = {}

    def falso(t, ini, timeout=3600):
        escritos["ini"] = ini.read_text("utf-8")
        (comun / "X.csv").write_text("n\n", encoding="utf-8")
    monkeypatch.setattr(terminal, "correr_tester", falso)

    def corre(**kw):
        verificar.correr_etapa(TerminalFalso(comun), experto="X", simbolo="XAUUSD", timeframe="4h",
                               params={"InpAtrN": 14}, salida_csv="X.csv", etiqueta="prueba", **kw)
        return escritos["ini"]
    return corre


def test_sin_ventana_operativa_las_dos_fechas_son_la_misma(correr):
    ini = correr(desde=DESDE_DATOS, hasta=HASTA)
    assert "FromDate=2018.05.10" in ini
    assert f"InpDesde={int(DESDE_DATOS.timestamp())}" in ini


def test_el_tramo_nuevo_calienta_desde_el_principio_pero_opera_desde_el_corte(correr):
    ini = correr(desde=DESDE_DATOS, hasta=HASTA, desde_operativo=CORTE)
    # El tester recorre desde 2018: el estado de los indicadores en el corte tiene que ser el mismo que en la
    # corrida original. Si arrancara en el corte, el port operaría con otros indicadores y el tramo no pegaría.
    assert "FromDate=2018.05.10" in ini
    assert f"InpDesde={int(CORTE.timestamp())}" in ini
    assert f"InpHasta={int(HASTA.timestamp())}" in ini


def test_el_deposito_siembra_la_equity_de_la_corrida(correr):
    assert "Deposit=1027.00" in correr(desde=DESDE_DATOS, hasta=HASTA, desde_operativo=CORTE, deposito=1027.0)
