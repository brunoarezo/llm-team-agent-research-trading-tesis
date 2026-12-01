import numpy as np
import pandas as pd
import pytest

from team_agent.analysis.series_broker import cierres_horarios, serie_broker

ORIGEN = pd.Timestamp("2018-01-01T00:00:00")


def barras(precios: list[float], inicio="2022-03-30 08:00") -> pd.DataFrame:
    idx = pd.date_range(inicio, periods=len(precios), freq="5min")
    return pd.DataFrame({"open": precios, "high": precios, "low": precios, "close": precios, "volume": 1.0}, index=idx)


def operacion(**kw) -> dict:
    base = dict(direccion="largo", barra_ejecucion_entrada="2022-03-30 08:00", precio_entrada=100.0,
                barra_ejecucion_salida="2022-03-30 10:00", precio_salida=102.0, tamano=1000.0, lotes=0.01,
                beneficio=200.0, swap=-3.0, comision=-1.0, aviso="")
    base.update(kw)
    return base


def test_cierres_horarios_toma_el_ultimo_de_cada_hora_y_arrastra_huecos():
    b = barras([1.0, 2.0, 3.0] + [np.nan] * 0, inicio="2022-03-30 08:45")
    c = cierres_horarios(b)
    assert c.index[0] == pd.Timestamp("2022-03-30 08:00")
    assert c.iloc[0] == 3.0  # 08:45, 08:50, 08:55 caen en la hora 08:00


def test_una_pata_larga_se_marca_a_mercado_y_termina_en_su_beneficio():
    # Precio 100 durante la hora 08, 101 en la 09, 102 al salir a las 10:00.
    b = barras([100.0] * 12 + [101.0] * 12 + [102.0] * 12)
    s = serie_broker(pd.DataFrame([operacion()]), lambda _: cierres_horarios(b), deposito=10_000,
                     inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="xauusd")
    r = np.array(s["outsample"]["r"])
    assert len(r) == 24
    assert s["outsample"]["desde"] == int((pd.Timestamp("2022-03-30") - ORIGEN) / pd.Timedelta(hours=1))
    assert r[8] == pytest.approx(0.0)          # cierre de la hora 08 en 100: sin flotante todavía
    assert r[9] == pytest.approx(100 / 10_000)  # cierre de la hora 09 en 101: +100
    assert r[10] == pytest.approx((200 - 100 - 1) / 10_000)  # salida: llega a 200 y paga 1 de comisión
    assert r[11:].sum() == pytest.approx(0.0)
    assert np.array(s["swap"]["r"])[10] == pytest.approx(-3 / 10_000)
    assert sum(s["swap"]["r"]) == pytest.approx(-3 / 10_000)


def test_una_pata_corta_invierte_el_signo_y_el_valor_por_punto_sale_de_la_operacion():
    b = barras([100.0] * 12 + [99.0] * 12 + [98.0] * 12)
    op = operacion(direccion="corto", precio_salida=98.0, beneficio=400.0)  # 200 por punto
    s = serie_broker(pd.DataFrame([op]), lambda _: cierres_horarios(b), deposito=10_000,
                     inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="xauusd")
    r = np.array(s["outsample"]["r"])
    assert r[9] == pytest.approx(200 / 10_000)
    assert r[10] == pytest.approx((400 - 200 - 1) / 10_000)


def test_dos_patas_de_un_par_usan_cada_una_su_simbolo():
    cierres = {"gbpjpy": cierres_horarios(barras([150.0] * 12 + [151.0] * 24)),
               "eurjpy": cierres_horarios(barras([130.0] * 12 + [129.0] * 24))}
    filas = [operacion(simbolo="GBPJPY", precio_entrada=150.0, precio_salida=151.0, beneficio=100.0, comision=-1.0, swap=0.0),
             operacion(simbolo="EURJPY", direccion="corto", precio_entrada=130.0, precio_salida=129.0, beneficio=50.0, comision=-2.0, swap=0.0)]
    s = serie_broker(pd.DataFrame(filas), lambda sym: cierres[sym], deposito=1_000, inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="")
    r = np.array(s["outsample"]["r"])
    assert r[9] == pytest.approx((100 + 50) / 1_000)
    assert r[10] == pytest.approx((-1 - 2) / 1_000)


def test_movimiento_nulo_aporta_solo_en_la_salida_y_las_abiertas_se_ignoran():
    b = barras([100.0] * 36)
    filas = [operacion(precio_salida=100.0, beneficio=-5.0), operacion(barra_ejecucion_salida=np.nan, precio_salida=np.nan)]
    s = serie_broker(pd.DataFrame(filas), lambda _: cierres_horarios(b), deposito=1_000, inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="x")
    r = np.array(s["outsample"]["r"])
    assert r[10] == pytest.approx((-5 - 1) / 1_000)
    assert np.count_nonzero(r) == 1


def test_recorta_al_tramo_y_reparte_lo_que_cae_dentro():
    # La operación entra el 29 y sale el 30: solo cuenta la variación dentro del 30.
    b = barras([100.0] * 12 * 24 + [103.0] * 12 * 24, inicio="2022-03-29 00:00")
    op = operacion(barra_ejecucion_entrada="2022-03-29 08:00", barra_ejecucion_salida="2022-03-30 10:00", precio_salida=103.0, beneficio=300.0)
    s = serie_broker(pd.DataFrame([op]), lambda _: cierres_horarios(b), deposito=1_000, inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="x")
    r = np.array(s["outsample"]["r"])
    assert len(r) == 24
    # Al cierre del 29 el flotante ya era 0 (precio 100); el 30 a las 00 marca 103 → +300, y la salida solo suma la comisión.
    assert r[0] == pytest.approx(300 / 1_000)
    assert r[10] == pytest.approx(-1 / 1_000)


def test_rechaza_deposito_invalido_y_columnas_faltantes():
    b = barras([100.0] * 12)
    with pytest.raises(ValueError):
        serie_broker(pd.DataFrame([operacion()]), lambda _: cierres_horarios(b), deposito=0, inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="x")
    with pytest.raises(ValueError):
        serie_broker(pd.DataFrame([{"direccion": "largo"}]), lambda _: cierres_horarios(b), deposito=1, inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="x")


def test_sin_marcar_a_mercado_todo_el_beneficio_cae_en_la_hora_de_salida():
    b = barras([100.0] * 12 + [101.0] * 12 + [102.0] * 12)
    s = serie_broker(pd.DataFrame([operacion()]), lambda _: cierres_horarios(b), deposito=10_000,
                     inicio="2022-03-30", fin="2022-03-30", simbolo_defecto="x", marcar_a_mercado=False)
    r = np.array(s["outsample"]["r"])
    assert r[9] == pytest.approx(0.0)
    assert r[10] == pytest.approx((200 - 1) / 10_000)
    assert s["fuente"] == "broker-balance"
