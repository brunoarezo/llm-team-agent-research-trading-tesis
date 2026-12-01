"""HRP sobre las estrategias aprobadas (decisions/0068)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.portfolio_creator import (
    MIN_OBSERVACIONES, matriz_de_retornos, run_portfolio_creator)

FECHAS = pd.date_range("2022-01-01", periods=400, freq="h")


def serie(media=0.0005, sigma=0.01, semilla=0, n=400, indice=None):
    idx = indice if indice is not None else FECHAS[:n]
    return pd.Series(np.random.default_rng(semilla).normal(media, sigma, len(idx)), index=idx)


class TestLaMatrizDeRetornos:
    """Donde esto se rompe en silencio: cada estrategia opera en días
    distintos y un `dropna` deja solo las fechas en que todas coincidieron."""

    def test_los_dias_sin_operar_valen_cero_no_ausente(self):
        a = pd.Series([0.01, 0.02], index=FECHAS[:2])
        b = pd.Series([0.03], index=FECHAS[2:3])
        m = matriz_de_retornos({"a": a, "b": b})
        assert len(m) == 3, "el calendario es la unión, no la intersección"
        assert m.loc[FECHAS[2], "a"] == 0.0
        assert m.loc[FECHAS[0], "b"] == 0.0

    def test_dos_estrategias_sin_dias_en_comun_no_se_pierden(self):
        """Con intersección quedarían cero filas y la correlación sería NaN."""
        a = pd.Series([0.01] * 5, index=FECHAS[:5])
        b = pd.Series([0.02] * 5, index=FECHAS[10:15])
        m = matriz_de_retornos({"a": a, "b": b})
        assert len(m) == 10
        assert not m.isna().any().any()

    def test_queda_ordenada_por_fecha(self):
        m = matriz_de_retornos({"a": serie(semilla=1), "b": serie(semilla=2)})
        assert m.index.is_monotonic_increasing

    def test_sin_series_devuelve_un_marco_vacio(self):
        assert matriz_de_retornos({}).empty


class TestElReparto:
    def test_los_pesos_suman_uno(self):
        r = run_portfolio_creator({f"s{i}": serie(semilla=i) for i in range(5)})
        assert sum(r.pesos.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(p >= 0 for p in r.pesos.values())

    def test_una_sola_estrategia_se_lleva_todo(self):
        """HRP necesita dos ramas que agrupar; con una no hay nada que repartir."""
        r = run_portfolio_creator({"unica": serie()})
        assert r.pesos == {"unica": 1.0}
        assert r.n_estrategias == 1

    def test_da_menos_peso_conjunto_a_un_grupo_correlacionado(self):
        """Tres estrategias casi idénticas no deberían llevarse tres veces el
        peso de una independiente: es lo que HRP existe para evitar."""
        base = serie(semilla=7)
        ruido = lambda s: base + serie(media=0, sigma=0.001, semilla=s)
        r = run_portfolio_creator({
            "clon_a": ruido(1), "clon_b": ruido(2), "clon_c": ruido(3),
            "independiente": serie(semilla=99)})
        grupo = r.pesos["clon_a"] + r.pesos["clon_b"] + r.pesos["clon_c"]
        assert r.pesos["independiente"] > grupo / 3, (
            "la independiente debe pesar más que el promedio de los clones")

    def test_calcula_sharpe_y_caida(self):
        r = run_portfolio_creator({f"s{i}": serie(media=0.001, semilla=i) for i in range(4)})
        assert r.sharpe > 0
        assert -1.0 <= r.max_drawdown <= 0.0

    def test_la_concentracion_es_menor_cuanto_mas_repartido(self):
        pocas = run_portfolio_creator({f"s{i}": serie(semilla=i) for i in range(2)})
        muchas = run_portfolio_creator({f"s{i}": serie(semilla=i) for i in range(8)})
        assert muchas.concentracion < pocas.concentracion


class TestQueSeExcluyeYPorQue:
    """Sin declarar las exclusiones, el reparto parecería completo sin serlo."""

    def test_una_serie_demasiado_corta_queda_fuera_y_se_dice(self):
        corta = serie(n=MIN_OBSERVACIONES - 1)
        r = run_portfolio_creator({"buena": serie(semilla=1), "otra": serie(semilla=2),
                                   "corta": corta})
        assert "corta" not in r.pesos
        assert "observaciones" in r.excluidas["corta"]

    def test_una_serie_constante_queda_fuera(self):
        plana = pd.Series([0.0] * 400, index=FECHAS)
        r = run_portfolio_creator({"buena": serie(semilla=1), "otra": serie(semilla=2),
                                   "plana": plana})
        assert "plana" not in r.pesos
        assert "constantes" in r.excluidas["plana"]

    def test_sin_ninguna_usable_no_revienta(self):
        r = run_portfolio_creator({"corta": serie(n=3)})
        assert r.pesos == {} and r.n_estrategias == 0
        assert r.excluidas

    def test_las_excluidas_no_cuentan_en_el_total(self):
        r = run_portfolio_creator({"a": serie(semilla=1), "b": serie(semilla=2),
                                   "corta": serie(n=5)})
        assert r.n_estrategias == 2


class TestLaVolatilidadComunQuitaElSesgoDeQuienOperaMenos:
    """HRP reparte por varianza, y en estrategias con exposiciones distintas
    poca varianza significa "casi nunca opera", no "más segura".

    Medido sobre las once aprobadas, el reparto crudo correlacionaba −0,99 con
    la volatilidad y −0,05 con el Sharpe: el 51% se lo llevaba la que opera el
    2% del tiempo (decisions/0069).
    """

    def _grupo(self):
        """Una que apenas opera (vol mínima) y tres normales."""
        rara = serie(media=0.0002, sigma=0.0005, semilla=1)
        return {"apenas_opera": rara,
                **{f"normal_{i}": serie(media=0.0005, sigma=0.01, semilla=10 + i)
                   for i in range(3)}}

    def test_sin_escalar_la_que_apenas_opera_domina(self):
        r = run_portfolio_creator(self._grupo(), volatilidad_comun=False)
        assert r.pesos["apenas_opera"] > 0.5

    def test_al_escalar_el_reparto_se_aplana(self):
        r = run_portfolio_creator(self._grupo(), volatilidad_comun=True)
        assert r.pesos["apenas_opera"] < 0.5
        assert r.concentracion < run_portfolio_creator(
            self._grupo(), volatilidad_comun=False).concentracion

    def test_declara_cuanto_apalanca_a_cada_una(self):
        """Escalar una estrategia poco activa hasta la volatilidad mediana es
        apalancarla, y su coste de financiación no está modelado."""
        r = run_portfolio_creator(self._grupo(), volatilidad_comun=True)
        assert r.escalas["apenas_opera"] > 5
        assert r.apalancamiento_maximo == r.escalas["apenas_opera"]

    def test_sin_escalar_no_apalanca_nada(self):
        r = run_portfolio_creator(self._grupo(), volatilidad_comun=False)
        assert r.apalancamiento_maximo == 1.0

    def test_usa_la_mediana_y_no_la_media(self):
        """Una sola estrategia muy volátil arrastraría el objetivo y
        apalancaría a todas las demás."""
        from team_agent.agents.portfolio_creator import (
            escalar_a_volatilidad_comun, matriz_de_retornos)

        g = {f"n{i}": serie(sigma=0.01, semilla=i) for i in range(5)}
        g["monstruo"] = serie(sigma=0.20, semilla=99)
        _, escalas = escalar_a_volatilidad_comun(matriz_de_retornos(g))
        normales = [escalas[f"n{i}"] for i in range(5)]
        assert all(0.8 < e < 1.25 for e in normales), (
            "con la media, el monstruo habría apalancado a las normales")
        assert escalas["monstruo"] < 0.2, "al monstruo se le baja el peso"

    def test_los_pesos_siguen_sumando_uno(self):
        r = run_portfolio_creator(self._grupo(), volatilidad_comun=True)
        assert sum(r.pesos.values()) == pytest.approx(1.0, abs=1e-6)
