"""Comparar contra no hacer nada.

Dos estrategias llegaron a los gates con Sharpe fuera de muestra de 1,13 y 1,35,
meseta del 96% y todos los vecinos aguantando. Pasaban todo. Ninguno de los seis
gates podía ver que **rendían peor que comprar el activo y esperar**: todos
miden la serie de la estrategia contra sí misma (decisions/0039).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting.referencia import contrastar, tiempo_en_mercado


def ohlcv(precios) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=len(precios), freq="h")
    c = pd.Series(precios, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})


def señales(indices_entrada, indices_salida, n):
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    e = pd.Series(False, index=idx)
    s = pd.Series(False, index=idx)
    e.iloc[list(indices_entrada)] = True
    s.iloc[list(indices_salida)] = True
    return e, s


class TestTiempoEnMercado:
    def test_una_operacion_que_ocupa_la_mitad(self):
        e, s = señales([0], [5], 10)
        assert tiempo_en_mercado(e, s) == pytest.approx(0.5)

    def test_nunca_entra(self):
        e, s = señales([], [], 10)
        assert tiempo_en_mercado(e, s) == 0.0

    def test_entra_y_no_sale_cuenta_hasta_el_final(self):
        e, s = señales([2], [], 10)
        assert tiempo_en_mercado(e, s) == pytest.approx(0.8)

    def test_una_barra_que_entra_y_sale_a_la_vez_cuenta_como_dentro(self):
        """Un giro directo: se cierra y se reabre en la misma barra."""
        idx = pd.date_range("2020-01-01", periods=4, freq="h")
        e = pd.Series([True, False, True, False], index=idx)
        s = pd.Series([False, False, True, True], index=idx)
        assert tiempo_en_mercado(e, s) == pytest.approx(0.75)


class TestContraste:
    def test_una_estrategia_que_es_el_activo_no_lo_supera(self):
        """El caso real: comprada casi siempre sobre un activo que sube."""
        precios = list(np.linspace(100, 200, 200))
        datos = ohlcv(precios)
        e, s = señales([0], [], len(precios))
        # Sus retornos SON los del activo: esta dentro todo el tiempo.
        retornos = datos["close"].pct_change().dropna()

        c = contrastar(datos, retornos, e, s, "1h")
        assert c.tiempo_en_mercado == pytest.approx(1.0)
        assert c.sharpe_estrategia == pytest.approx(c.sharpe_referencia, rel=0.01)
        assert c.es_practicamente_comprar_y_mantener

    def test_una_estrategia_peor_que_el_activo_se_detecta(self):
        precios = list(np.linspace(100, 200, 200))
        datos = ohlcv(precios)
        e, s = señales([0], [], len(precios))
        # La mitad del retorno del activo, con el mismo ruido: peor Sharpe.
        rng = np.random.default_rng(0)
        retornos = datos["close"].pct_change().dropna() * 0.5 + rng.normal(0, 0.01, 199)

        c = contrastar(datos, retornos, e, s, "1h")
        assert not c.bate_a_la_referencia
        assert c.exceso_sharpe < 0

    def test_una_estrategia_selectiva_que_gana_no_se_etiqueta(self):
        """Poco tiempo dentro y mejor Sharpe: eso sí es elegir momentos."""
        precios = list(np.linspace(100, 120, 200))
        datos = ohlcv(precios)
        e, s = señales([10], [40], len(precios))
        retornos = pd.Series(0.01, index=datos.index[1:])

        c = contrastar(datos, retornos, e, s, "1h")
        assert c.tiempo_en_mercado < 0.2
        assert not c.es_practicamente_comprar_y_mantener

    def test_el_exceso_se_mide_contra_ENTRAR_AL_AZAR(self):
        """Y no contra el activo entero.

        Una estrategia dentro del mercado una fracción `f` acumula `f` veces el
        retorno pero solo `√f` veces la desviación típica, así que entrar al
        azar ya da `√f` del Sharpe del activo. Exigirle el Sharpe completo a
        una con 52% de exposición es pedirle habilidad solo para empatar
        (decisions/0045).
        """
        datos = ohlcv(list(np.linspace(100, 110, 100)))
        e, s = señales([0], [50], 100)
        c = contrastar(datos, datos["close"].pct_change().dropna(), e, s, "1h")

        assert c.sharpe_sin_habilidad == pytest.approx(
            (c.tiempo_en_mercado ** 0.5) * c.sharpe_referencia)
        assert c.exceso_sharpe == pytest.approx(
            c.sharpe_estrategia - c.sharpe_sin_habilidad)
        # La comparación contra el activo entero se conserva: responde otra
        # pregunta, si conviene tenerla EN LUGAR del activo.
        assert c.exceso_sobre_comprar_y_mantener == pytest.approx(
            c.sharpe_estrategia - c.sharpe_referencia)

    def test_con_exposicion_total_las_dos_referencias_coinciden(self):
        """Con `f = 1`, √f = 1 y el modelo nulo se reduce a comprar y mantener."""
        datos = ohlcv(list(np.linspace(100, 130, 200)))
        e, s = señales([0], [], 200)
        c = contrastar(datos, datos["close"].pct_change().dropna(), e, s, "1h")
        assert c.tiempo_en_mercado == pytest.approx(1.0)
        assert c.sharpe_sin_habilidad == pytest.approx(c.sharpe_referencia)

    def test_menos_exposicion_baja_el_liston(self):
        datos = ohlcv(list(np.linspace(100, 130, 200)))
        mucho, _ = señales([0], [], 200)
        poco_e, poco_s = señales([10], [40], 200)
        r = datos["close"].pct_change().dropna()
        a = contrastar(datos, r, mucho, pd.Series(False, index=datos.index), "1h")
        b = contrastar(datos, r, poco_e, poco_s, "1h")
        assert b.sharpe_sin_habilidad < a.sharpe_sin_habilidad

    def test_reducir_la_caida_es_otra_forma_de_aportar(self):
        """El Sharpe castiga la volatilidad al alza igual que la de bajada."""
        datos = ohlcv([100 + 20 * np.sin(i / 8) + i * 0.05 for i in range(300)])
        e, s = señales([10], [30], 300)
        suave = pd.Series(np.full(299, 0.0005), index=datos.index[1:])
        c = contrastar(datos, suave, e, s, "1h")
        assert c.dd_estrategia == pytest.approx(0.0, abs=1e-9)
        assert c.dd_referencia < -0.01
        assert c.reduce_la_caida

    def test_sin_retornos_no_revienta(self):
        datos = ohlcv([100, 101, 102])
        e, s = señales([], [], 3)
        c = contrastar(datos, pd.Series(dtype=float), e, s, "1h")
        assert c.retorno_estrategia == 0.0
        assert c.tiempo_en_mercado == 0.0


class TestContrasteDeUnPar:
    """La referencia de un par es la cartera 50/50 de sus patas compradas.

    Usar cero convertiría el gate en un trámite: cualquier estrategia con
    retorno positivo lo pasaría (decisions/0043).
    """

    def _par(self, subida_a, subida_b, n=200):
        a = ohlcv(list(np.linspace(100, 100 * (1 + subida_a), n)))
        b = ohlcv(list(np.linspace(100, 100 * (1 + subida_b), n)))
        return a, b

    def test_la_referencia_es_la_media_de_las_dos_patas(self):
        from team_agent.backtesting.referencia import contrastar_par

        a, b = self._par(0.20, 0.00)
        e, s = señales([0], [], 200)
        c = contrastar_par(a, b, pd.Series(dtype=float), e, s, "1h")
        # +20% y 0% -> la cartera 50/50 sube ~10%
        assert c.retorno_referencia == pytest.approx(0.10, abs=0.01)

    def test_no_usa_cero_como_referencia(self):
        """Con cero, cualquier retorno positivo 'batiría' al mercado."""
        from team_agent.backtesting.referencia import contrastar_par

        a, b = self._par(0.30, 0.30)
        e, s = señales([0], [], 200)
        c = contrastar_par(a, b, pd.Series(dtype=float), e, s, "1h")
        assert c.sharpe_referencia != 0.0
        assert c.retorno_referencia > 0.2

    def test_un_par_neutral_en_mercado_alcista_queda_por_debajo(self):
        """Se asume y se mide: no descalifica, pero el número lo dice."""
        from team_agent.backtesting.referencia import contrastar_par

        a, b = self._par(0.40, 0.40)
        e, s = señales([0], [40], 200)
        # Un par neutral: retorno pequeño y estable.
        rng = np.random.default_rng(0)
        retornos = pd.Series(rng.normal(0.0001, 0.002, 199), index=a.index[1:])
        c = contrastar_par(a, b, retornos, e, s, "1h")
        assert not c.bate_a_la_referencia
        assert c.tiempo_en_mercado < 0.3, "no está siempre dentro"
        assert not c.es_practicamente_comprar_y_mantener
