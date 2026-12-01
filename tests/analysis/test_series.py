import numpy as np
import pandas as pd
import pytest

from team_agent.analysis.series import decimar, serie_en


def _serie(n: int) -> pd.Series:
    idx = pd.date_range("2018-01-01", periods=n, freq="5min")
    return pd.Series(np.linspace(0, 1, n), index=idx)


def _marcas(n: int, freq: str = "1D", inicio: str = "2018-01-01") -> list[dict]:
    return [{"t": t.isoformat(), "v": 0.0}
            for t in pd.date_range(inicio, periods=n, freq=freq)]


def test_una_serie_corta_pasa_entera():
    s = _serie(50)
    assert len(decimar(s, 2000)) == 50


def test_una_serie_larga_se_reduce_al_tope():
    assert len(decimar(_serie(200_000), 2000)) <= 2000


def test_conserva_el_minimo_de_la_curva():
    """Decimar por muestreo regular borra el maximo drawdown.

    Es el numero que todo el mundo mira en una curva de drawdown, y cae en un
    unico punto: si el decimado lo pierde, el grafico miente sobre lo peor que
    le paso a la estrategia.
    """
    s = _serie(100_000)
    s.iloc[54_321] = -0.9        # el minimo, en un indice que no es multiplo de nada

    v = [p["v"] for p in decimar(s, 2000)]
    assert min(v) == -0.9


def test_conserva_el_maximo_de_la_curva():
    s = _serie(100_000)
    s.iloc[13_577] = 9.9
    assert max(p["v"] for p in decimar(s, 2000)) == 9.9


def test_conserva_los_extremos_temporales():
    s = _serie(100_000)
    p = decimar(s, 2000)
    assert p[0]["t"] == s.index[0].isoformat()
    assert p[-1]["t"] == s.index[-1].isoformat()


def test_una_serie_vacia_da_lista_vacia():
    assert decimar(pd.Series(dtype=float), 2000) == []


# ------------------------------------------------------------------- serie_en

def test_serie_en_conserva_largo_e_instantes_si_la_cubre():
    """La garantia central: cuando la serie muestreada cubre todas las
    marcas, el resultado trae exactamente un punto por marca, con las mismas
    marcas de tiempo — sin eso el grafico empareja fechas distintas por
    posicion."""
    marcas = _marcas(5)
    s = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0],
                  index=pd.date_range("2018-01-01", periods=5, freq="1D"))
    r = serie_en(s, marcas)
    assert len(r) == len(marcas)
    assert [p["t"] for p in r] == [m["t"] for m in marcas]


def test_serie_en_rebasa_al_primer_valor():
    """`alineada / alineada.iloc[0]`: el primer punto sale siempre en 1.0,
    para poder comparar curvas que arrancan en escalas distintas."""
    marcas = _marcas(3)
    s = pd.Series([50.0, 55.0, 60.0],
                  index=pd.date_range("2018-01-01", periods=3, freq="1D"))
    r = serie_en(s, marcas)
    assert r[0]["v"] == 1.0
    assert r[1]["v"] == pytest.approx(55.0 / 50.0)
    assert r[2]["v"] == pytest.approx(60.0 / 50.0)


def test_serie_en_una_serie_incompleta_da_lista_vacia():
    """Caso real: la curva de 'mejor' (la estrategia mas fuerte del
    portfolio) puede haber entrado despues que el HRP, cuyas marcas arrancan
    antes. `ffill` no tiene de donde arrastrar un valor previo a la primera
    fecha de la serie, asi que esas marcas tempranas salen NaN.

    Antes de este fix la funcion devolvia lo que si se pudo alinear — una
    lista MAS CORTA que `marcas` — y eso es justo lo peligroso: el grafico
    empareja por posicion, no por fecha, asi que una lista corta se dibuja
    como si estuviera alineada y compara contra fechas que no son las suyas.
    Se midio en produccion: 5 de 682 fichas publicadas tenian la referencia
    mas corta que la equity por esto mismo. Ahora, si no cubre CADA marca,
    devuelve `[]` entero en vez de una version recortada."""
    marcas = _marcas(5)
    s = pd.Series([10.0, 11.0, 12.0],
                  index=pd.date_range("2018-01-03", periods=3, freq="1D"))
    assert serie_en(s, marcas) == []


def test_serie_en_una_serie_que_cubre_todo_da_un_punto_por_marca():
    """El lado positivo del mismo fix: si la serie muestreada arranca antes
    o junto con la primera marca y sigue mas alla de la ultima, no hay
    ninguna marca sin cobertura y el resultado trae exactamente un punto por
    marca — la lista vacia es solo para el caso incompleto, no para este."""
    marcas = _marcas(5)
    s = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                  index=pd.date_range("2017-12-30", periods=7, freq="1D"))
    r = serie_en(s, marcas)
    assert len(r) == len(marcas)
    assert [p["t"] for p in r] == [m["t"] for m in marcas]


def test_serie_en_arrastra_el_ultimo_valor_tras_su_fin():
    """El caso simetrico: cuando la serie muestreada termina ANTES de la
    ultima marca, `ffill` sigue arrastrando su ultimo valor conocido hacia
    las marcas posteriores — el largo SI se mantiene igual al de `marcas`, y
    la cola queda repetida con el ultimo valor real."""
    marcas = _marcas(5)
    s = pd.Series([10.0, 11.0, 12.0],
                  index=pd.date_range("2018-01-01", periods=3, freq="1D"))
    r = serie_en(s, marcas)
    assert len(r) == len(marcas)
    assert [p["t"] for p in r] == [m["t"] for m in marcas]
    assert r[3]["v"] == r[4]["v"] == pytest.approx(12.0 / 10.0)


def test_serie_en_serie_vacia_da_lista_vacia():
    assert serie_en(pd.Series(dtype=float), _marcas(3)) == []


def test_serie_en_marcas_vacias_da_lista_vacia():
    s = pd.Series([1.0, 2.0], index=pd.date_range("2018-01-01", periods=2, freq="1D"))
    assert serie_en(s, []) == []
