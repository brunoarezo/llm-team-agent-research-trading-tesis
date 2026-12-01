"""BHY y descuento de Sharpe a nivel de equipo (decisions/0065)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from team_agent.analysis.multiple_testing import (
    bhy, constante_yekutieli, contrastar_equipo, p_valor_de,
    sharpe_descontado)


def serie(media, n=2000, sigma=0.01, semilla=0):
    idx = pd.date_range("2018-01-01", periods=n, freq="h")
    return pd.Series(np.random.default_rng(semilla).normal(media, sigma, n), index=idx)


class TestConstanteDeYekutieli:
    """c(M) = Σ 1/i es lo que hace el procedimiento válido bajo dependencia
    arbitraria: dos estrategias sobre el mismo instrumento no son
    independientes."""

    def test_es_la_serie_armonica(self):
        assert constante_yekutieli(1) == pytest.approx(1.0)
        assert constante_yekutieli(3) == pytest.approx(1 + 1 / 2 + 1 / 3)

    def test_crece_con_el_numero_de_pruebas(self):
        assert constante_yekutieli(225) > constante_yekutieli(25) > constante_yekutieli(5)

    def test_con_cero_pruebas_no_divide_por_cero(self):
        assert constante_yekutieli(0) == 1.0


class TestBHY:
    def test_sin_ninguna_significativa_no_rechaza_nada(self):
        rechaza, _ = bhy([0.4, 0.6, 0.9, 0.75])
        assert not any(rechaza)

    def test_una_muy_significativa_sobrevive(self):
        rechaza, _ = bhy([1e-8, 0.4, 0.6, 0.9])
        assert rechaza[0] and not any(rechaza[1:])

    def test_es_mas_estricto_cuantas_mas_pruebas_haya(self):
        """El mismo p sobrevive con pocas pruebas y no con muchas: es
        exactamente lo que la corrección existe para hacer."""
        p = 0.002
        assert bhy([p] + [0.5] * 4)[0][0]
        assert not bhy([p] + [0.5] * 400)[0][0]

    def test_respeta_el_orden_de_entrada(self):
        rechaza, ajustado = bhy([0.5, 1e-9, 0.7])
        assert rechaza == [False, True, False]
        assert ajustado[1] < ajustado[0]

    def test_el_p_ajustado_es_monotono(self):
        _, ajustado = bhy([1e-6, 1e-4, 0.01, 0.2, 0.5])
        assert all(a <= b for a, b in zip(ajustado, ajustado[1:]))

    def test_el_p_ajustado_no_pasa_de_uno(self):
        _, ajustado = bhy([0.9, 0.95, 0.99])
        assert all(a <= 1.0 for a in ajustado)

    def test_los_nan_no_se_rechazan_ni_estorban(self):
        rechaza, ajustado = bhy([float("nan"), 1e-9, 0.5])
        assert rechaza == [False, True, False]
        assert math.isnan(ajustado[0])

    def test_una_q_mas_alta_deja_pasar_mas(self):
        p = [0.001, 0.01, 0.03, 0.4, 0.6]
        assert sum(bhy(p, q=0.30)[0]) >= sum(bhy(p, q=0.05)[0])

    def test_lista_vacia(self):
        assert bhy([]) == ([], [])


class TestDescuentoDeSharpe:
    """Harvey y Liu: se lleva el p ajustado a un t y se pregunta qué Sharpe lo
    habría producido."""

    def test_un_p_corregido_peor_descuenta_mas(self):
        assert sharpe_descontado(0.05, 0.20, 1000) < sharpe_descontado(0.05, 0.001, 1000)

    def test_un_p_de_uno_deja_el_sharpe_en_cero(self):
        assert sharpe_descontado(0.05, 1.0, 1000) == 0.0

    def test_nunca_devuelve_negativo_para_un_sharpe_positivo(self):
        assert sharpe_descontado(0.05, 0.99, 1000) >= 0.0

    def test_sin_observaciones_no_se_puede_calcular(self):
        assert math.isnan(sharpe_descontado(0.05, 0.1, 1))


class TestPValorDeUnaSerie:
    def test_una_serie_con_deriva_clara_da_p_bajo(self):
        assert p_valor_de(serie(0.002)) < 0.01

    def test_ruido_puro_da_p_alto(self):
        assert p_valor_de(serie(0.0, semilla=3)) > 0.10

    def test_una_serie_constante_no_tiene_sharpe(self):
        s = pd.Series([0.01] * 100, index=pd.date_range("2018-01-01", periods=100, freq="h"))
        assert math.isnan(p_valor_de(s))


class TestContrastarElEquipo:
    def test_corrige_contra_todo_lo_probado_no_solo_lo_aprobado(self):
        """El denominador es cuántas hipótesis se pusieron a prueba: las
        descartadas también se pusieron a prueba."""
        buena = {"buena": serie(0.002)}
        con_pocas = contrastar_equipo(buena)
        con_muchas = contrastar_equipo(
            {**buena, **{f"r{i}": serie(0.0, semilla=i + 1) for i in range(300)}})
        assert con_pocas[0].p_ajustado < con_muchas[0].p_ajustado

    def test_devuelve_una_fila_por_estrategia(self):
        r = contrastar_equipo({f"s{i}": serie(0.0, semilla=i) for i in range(5)})
        assert len(r) == 5
        assert {x.id for x in r} == {f"s{i}" for i in range(5)}

    def test_el_descuento_es_la_fraccion_que_se_lleva_la_correccion(self):
        r = contrastar_equipo({"a": serie(0.002), **{f"r{i}": serie(0.0, semilla=i + 1)
                                                     for i in range(50)}})
        a = next(x for x in r if x.id == "a")
        assert 0.0 <= a.descuento <= 1.0
        assert a.sharpe_descontado <= a.sharpe
