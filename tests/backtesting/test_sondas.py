"""Las tres sondas que arbitran el debate (decisions/0095).

Lo que fijan estos tests es la propiedad que hace útil a la sonda: devuelve una
cifra en la MISMA escala que el Sharpe que el Challenger ya vio, para que el
umbral que él fijó signifique algo. Y distingue "refutado" de "no concluyente".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from team_agent.backtesting import sondas as S


def _ohlcv(n: int = 400, semilla: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    precio = 100 + np.cumsum(rng.normal(0.02, 0.5, n))
    idx = pd.date_range("2022-06-01", periods=n, freq="1h")
    return pd.DataFrame(
        {"open": precio, "high": precio + 0.3, "low": precio - 0.3,
         "close": precio, "volume": 1_000.0},
        index=idx,
    )


def _ctx(ohlcv=None) -> S.ContextoSonda:
    ohlcv = _ohlcv() if ohlcv is None else ohlcv
    entries = pd.Series(False, index=ohlcv.index)
    exits = pd.Series(False, index=ohlcv.index)
    entries.iloc[::20] = True
    exits.iloc[10::20] = True
    return S.ContextoSonda(
        ohlcv=ohlcv, entries=entries, exits=exits,
        symbol="xauusd", timeframe="1h",
    )


class TestElCatalogoEstaCerrado:
    def test_son_exactamente_tres(self):
        """El conjunto entra en el hash congelado: agregar una cuarta después
        parte el experimento en dos."""
        assert S.SONDAS == (
            "subperiodo", "sin_mejores_operaciones", "retardo_de_ejecucion")

    def test_una_sonda_inventada_no_corre(self):
        with pytest.raises(ValueError):
            S.correr_sonda("leer_el_futuro", None, _ctx())


class TestSubperiodo:
    def test_devuelve_el_peor_tramo_y_el_detalle_de_todos(self):
        r = S.correr_sonda("subperiodo", 3, _ctx())
        assert r.sonda == "subperiodo"
        assert len(r.detalle) == 3
        finitos = [v for v in r.detalle.values() if v == v]
        assert r.valor == pytest.approx(min(finitos))

    def test_el_parametro_se_acota(self):
        """Un modelo puede pedir 40 tramos; con 400 barras eso no mide nada."""
        r = S.correr_sonda("subperiodo", 40, _ctx())
        assert len(r.detalle) <= 4


class TestSinMejoresOperaciones:
    def test_el_valor_esta_en_la_escala_del_sharpe_anualizado(self):
        """Si devolviera un Sharpe por operación, el umbral del modelo no
        significaría nada: son escalas distintas."""
        ctx = _ctx()
        r = S.correr_sonda("sin_mejores_operaciones", 2, ctx)
        assert r.valor is None or -20 < r.valor < 20

    def test_un_sharpe_base_de_cero_no_se_reporta_como_no_medido(
            self, monkeypatch):
        """0.0 es una medición válida y además es falsy: con
        `_limpio(...) or float("nan")` la estrategia que empata exactamente
        aparecía en el detalle como 'no se pudo medir'."""
        import dataclasses
        import math

        real = S._corre
        primera = {"hecha": False}

        def cero_la_primera(*a, **kw):
            bt = real(*a, **kw)
            if primera["hecha"]:
                return bt
            primera["hecha"] = True
            return dataclasses.replace(bt, sharpe_ratio=0.0)

        monkeypatch.setattr(S, "_corre", cero_la_primera)
        r = S.correr_sonda("sin_mejores_operaciones", 2, _ctx())
        assert r.detalle["sharpe_con_todas"] == 0.0
        assert not math.isnan(r.detalle["sharpe_con_todas"])

    def test_quitar_las_mejores_no_puede_mejorar_el_resultado(self):
        """Se compara contra el Sharpe REAL con todas las operaciones, que la
        propia sonda mide y publica en `detalle["sharpe_con_todas"]`."""
        ctx = _ctx()
        r = S.correr_sonda("sin_mejores_operaciones", 2, ctx)
        if r.valor is not None:
            sharpe_con_todas = r.detalle["sharpe_con_todas"]
            assert r.valor <= sharpe_con_todas + 1e-9


class TestRetardoDeEjecucion:
    def test_corre_y_reporta_la_cifra_con_una_barra_mas_de_retraso(self):
        r = S.correr_sonda("retardo_de_ejecucion", None, _ctx())
        assert r.sonda == "retardo_de_ejecucion"
        assert "retard" in r.resumen.lower()


class TestNoConcluyente:
    def test_sin_operaciones_el_valor_es_none_y_no_nan(self):
        """None es 'no concluyente'. NaN se colaría en una comparación y
        saldría False en silencio, que es lo mismo que dar por refutada una
        objeción sin haberla medido."""
        ohlcv = _ohlcv()
        ctx = S.ContextoSonda(
            ohlcv=ohlcv,
            entries=pd.Series(False, index=ohlcv.index),
            exits=pd.Series(False, index=ohlcv.index),
            symbol="xauusd", timeframe="1h",
        )
        r = S.correr_sonda("retardo_de_ejecucion", None, ctx)
        assert r.valor is None


class TestElConteoViajaConElDato:
    """El diseño lo promete: una sonda puede no ser concluyente por falta de
    operaciones, y el Challenger tiene que verlo antes de dictaminar sobre
    ella. `resumen` es lo único de la sonda que llega a su prompt."""

    def test_las_tres_dicen_sobre_cuantas_operaciones_midieron(self):
        ctx = _ctx()
        for nombre, parametro in (("subperiodo", 3),
                                  ("sin_mejores_operaciones", 2),
                                  ("retardo_de_ejecucion", None)):
            r = S.correr_sonda(nombre, parametro, ctx)
            assert r.n_operaciones is not None, nombre
            assert "operaciones" in r.resumen, nombre
            assert str(r.n_operaciones) in r.resumen, nombre


class TestReglaDeRefutacion:
    def _resultado(self, valor):
        return S.ResultadoSonda("subperiodo", 3, valor, {}, 50, "-")

    def test_por_encima_refuta_cuando_el_valor_aguanta(self):
        """'si el Sharpe se mantiene por encima de 0,8, retiro la objeción'."""
        assert S.refuta(self._resultado(1.2), 0.8, "por_encima") is True
        assert S.refuta(self._resultado(0.5), 0.8, "por_encima") is False

    def test_por_debajo_refuta_cuando_el_valor_no_llega(self):
        assert S.refuta(self._resultado(0.5), 0.8, "por_debajo") is True
        assert S.refuta(self._resultado(1.2), 0.8, "por_debajo") is False

    def test_sin_medicion_no_hay_veredicto(self):
        assert S.refuta(self._resultado(None), 0.8, "por_encima") is None


class TestElStopLlegaALasSondas:
    """Las sondas arbitran el debate sobre la MISMA estrategia que juzgan los
    gates, y esa estrategia incluye su stop (decisions/0117)."""

    def test_sin_stop_el_contexto_por_defecto_no_se_mueve(self):
        """El brazo de referencia: `stop_atr=None` da exactamente lo de antes."""
        ctx = _ctx()
        assert ctx.stop_atr is None
        for nombre in S.SONDAS:
            a = S.correr_sonda(nombre, 3, ctx)
            b = S.correr_sonda(nombre, 3, S.ContextoSonda(
                ohlcv=ctx.ohlcv, entries=ctx.entries, exits=ctx.exits,
                symbol=ctx.symbol, timeframe=ctx.timeframe, stop_atr=None))
            assert a == b

    def test_el_stop_llega_al_backtest_de_la_sonda(self):
        base = _ctx()
        con_stop = S.ContextoSonda(
            ohlcv=base.ohlcv, entries=base.entries, exits=base.exits,
            symbol=base.symbol, timeframe=base.timeframe, stop_atr=0.3)
        sin = S.correr_sonda("retardo_de_ejecucion", None, base)
        con = S.correr_sonda("retardo_de_ejecucion", None, con_stop)
        assert con.valor != sin.valor
