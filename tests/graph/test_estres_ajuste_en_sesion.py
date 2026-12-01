"""El gate de costes del ajuste, enhebrado de verdad por `session.py`.

`tests/backtesting/test_estres_ajuste.py` cubre el módulo en aislamiento. Lo
que falta —y lo que este archivo existe para cubrir— es el ORDEN: que corra
después de persistir los backtests y antes de que se evalúe nada, y que cuando
veta no llegue a gastarse ni un modelo (decisions/0143).
"""
from __future__ import annotations

import pytest

from team_agent.backtesting.estres_ajuste import EstresDeAjuste
from team_agent.graph import session as ses
from team_agent.graph.session import DROPPED_AT_GATES
from team_agent.schemas.strategy import StrategyIdea
from tests.graph.test_debate_en_sesion import (
    CHALLENGER_R1_JSON, CODIGO, RIESGO_JSON, _LLMPorRol, _Proveedor, _clientes,
    _memoria)

IDEA = {
    "name": "Reversión simple", "source": "self-generated", "type": "mean_reversion",
    "rationale": "vuelve a la media", "entry_condition": "precio bajo la media",
    "exit_condition": "precio sobre la media", "instruments": ["xauusd"],
    "timeframe": "1h", "risk_profile": "moderate", "regime_fit": ["sideways"],
    "param_hints": {},
}

MUERE = EstresDeAjuste(sharpe_costes_x2=-0.2, expectancy_neta_bps=0.3,
                       coste_ida_y_vuelta_bps=1.5, ratio_coste_expectancy=0.83)
SOBREVIVE = EstresDeAjuste(sharpe_costes_x2=0.9, expectancy_neta_bps=4.0,
                           coste_ida_y_vuelta_bps=1.5, ratio_coste_expectancy=0.27)


class _CorteEspia(Exception):
    """Señal de "aquí no se debería haber llegado"."""


def _llm_completo():
    return _LLMPorRol({"coder": CODIGO, "challenger_r1": CHALLENGER_R1_JSON,
                       "evaluator_r1": "resiste el doble de costes",
                       "risk_manager": RIESGO_JSON})


class TestSiElEdgeMuereNoSeEvaluaNada:
    def test_si_falla_no_se_evalua_nada(self, monkeypatch):
        monkeypatch.setattr(ses, "estres_de_ajuste", lambda *a, **k: MUERE)

        def revienta(*a, **k):
            raise _CorteEspia("run_validation corrió sobre una idea ya muerta")

        monkeypatch.setattr(ses, "run_validation", revienta)
        llm = _llm_completo()

        o = ses._process_idea(StrategyIdea(**IDEA), _Proveedor(), _clientes(llm),
                              _memoria(), 7)

        assert o.dropped_at == DROPPED_AT_GATES
        assert "doble de costes en el tramo de ajuste" in o.reason
        assert o.risk_manager_consulted is False
        assert o.veto_record is not None
        assert o.veto_record.scope == {
            "strategy_type": "mean_reversion", "symbol": "xauusd", "timeframe": "1h"}
        assert o.veto_record.auto_veto_triggered is True
        assert o.veto_record.session_number == 7
        assert o.veto_record.challenger_verdict is None
        # Ni un modelo de juicio: es el ahorro que justifica el gate.
        assert "challenger_r1" not in llm.roles
        assert "evaluator_r1" not in llm.roles
        assert "risk_manager" not in llm.roles

    def test_las_metricas_quedan_en_el_outcome_aunque_vete(self, monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr(ses, "estres_de_ajuste", lambda *a, **k: MUERE)
        monkeypatch.setattr(ses, "dsr_del_ajuste",
                            lambda *a, **k: SimpleNamespace(deflated=0.81))
        o = ses._process_idea(StrategyIdea(**IDEA), _Proveedor(),
                              _clientes(_llm_completo()), _memoria(), 1)
        assert o.sharpe_ajuste_costes_x2 == pytest.approx(-0.2)
        assert o.ratio_coste_expectancy == pytest.approx(0.83)
        # El DSR se calcula antes del gate de costes (decisions/0163).
        assert o.dsr_ajuste == pytest.approx(0.81)

    def test_si_pasa_el_outcome_lleva_las_metricas_y_sigue(self, monkeypatch):
        monkeypatch.setattr(ses, "estres_de_ajuste", lambda *a, **k: SOBREVIVE)
        llm = _llm_completo()

        o = ses._process_idea(StrategyIdea(**IDEA), _Proveedor(), _clientes(llm),
                              _memoria(), 1)

        assert o.sharpe_ajuste_costes_x2 == pytest.approx(0.9)
        assert o.ratio_coste_expectancy == pytest.approx(0.27)
        assert "challenger_r1" in llm.roles, "la idea siguió su camino"


class _StoreQueAnotaElOrden:
    """Lo mínimo de `SessionStore` que `_process_idea` toca, más el orden."""

    def __init__(self):
        self.orden: list[str] = []
        self.estres = None

    def record_code(self, strategy_id, source, valid):
        self.orden.append("record_code")
        return "codigo.py"

    def record_backtests(self, strategy_id, split, bt_is, bt_oos, params):
        self.orden.append("record_backtests")

    def record_stop(self, strategy_id, stop_atr):
        self.orden.append("record_stop")

    def record_estres_ajuste(self, strategy_id, estres):
        self.orden.append("record_estres_ajuste")
        self.estres = estres

    def record_outcome(self, outcome, idea, code_file, param_space, best_params,
                       veto_scope=None):
        self.orden.append("record_outcome")

    def record_validation(self, *a, **k):
        self.orden.append("record_validation")


def test_se_ejecuta_despues_de_persistir_los_backtests(monkeypatch):
    """Si corriera antes, una idea vetada por costes no dejaría en la base el
    backtest del tramo de ajuste que explica por qué murió."""
    monkeypatch.setattr(ses, "estres_de_ajuste", lambda *a, **k: MUERE)
    store = _StoreQueAnotaElOrden()

    ses._process_idea(StrategyIdea(**IDEA), _Proveedor(), _clientes(_llm_completo()),
                      _memoria(), 1, store)

    assert store.orden.index("record_backtests") < store.orden.index("record_estres_ajuste")
    assert store.orden.index("record_estres_ajuste") < store.orden.index("record_outcome")
    assert "record_validation" not in store.orden, (
        "sin fila en validation_reports, igual que el stop inerte")
    assert store.estres is MUERE


class TestElBacktestX2EsElMismoConCostesDobles:
    """T5-1/T5-2 (revisión final): los tests de arriba reemplazan
    `estres_de_ajuste` por una lambda que descarta sus argumentos, así que
    nada verificaba QUÉ backtest se le pasa. Un espía sobre el motor fija que
    el x2 es `bt_is` con `cost_multiplier=2.0` y nada más cambiado."""

    def _corta_en_el_estres(self, monkeypatch, capturado):
        def corta(bt_is, bt_is_x2, *a, **k):
            capturado["bt_is"], capturado["bt_is_x2"] = bt_is, bt_is_x2
            raise _CorteEspia("hasta aquí")
        monkeypatch.setattr(ses, "estres_de_ajuste", corta)

    def test_un_instrumento(self, monkeypatch):
        from dataclasses import replace

        llamadas = []
        real_bt = ses.run_backtest

        def espia(*a, **k):
            r = real_bt(*a, **k)
            llamadas.append((a, k, r))
            return r

        monkeypatch.setattr(ses, "run_backtest", espia)
        # Un stop distinto de None, para que "el mismo stop" signifique algo.
        real_opt = ses.run_optimizer
        monkeypatch.setattr(ses, "run_optimizer",
                            lambda *a, **k: replace(real_opt(*a, **k), best_stop_atr=2.5))
        monkeypatch.setattr(ses, "revisar_stop", lambda *a, **k: None)
        capturado = {}
        self._corta_en_el_estres(monkeypatch, capturado)

        with pytest.raises(_CorteEspia):
            ses._process_idea(StrategyIdea(**IDEA), _Proveedor(),
                              _clientes(_llm_completo()), _memoria(), 1)

        assert len(llamadas) == 3, "bt_is, bt_oos y el x2"
        (a_is, k_is, r_is), _, (a_x2, k_x2, r_x2) = llamadas
        assert capturado["bt_is"] is r_is and capturado["bt_is_x2"] is r_x2
        assert k_x2.get("cost_multiplier") == 2.0
        assert k_is.get("cost_multiplier", 1.0) == 1.0
        assert k_x2.get("stop_atr") == k_is.get("stop_atr") == 2.5
        # Mismo tramo y mismas señales: los mismos objetos que `bt_is`.
        assert a_x2[0] is a_is[0]
        assert a_x2[1] is a_is[1] and a_x2[2] is a_is[2]
        assert a_x2[3:] == a_is[3:]

    def test_un_par(self, monkeypatch):
        import numpy as np
        import pandas as pd
        from types import SimpleNamespace

        from team_agent.data.provider import split_is_oos

        class _ProveedorPar:
            def __init__(self):
                n = 6000
                x = np.arange(n)
                idx = pd.date_range("2024-01-01", periods=n, freq="4h")

                def serie(c):
                    return pd.DataFrame({"open": c, "high": c + 0.4, "low": c - 0.4,
                                         "close": c, "volume": np.ones(n)}, index=idx)
                self._s = {
                    "xauusd": split_is_oos(serie(100 + 5 * np.sin(x / 9) + x * 0.001),
                                           0.5, embargo_bars=40),
                    "xagusd": split_is_oos(serie(50 + 2 * np.cos(x / 13) + x * 0.0005),
                                           0.5, embargo_bars=40),
                }

            def get(self, symbol, timeframe):
                return self._s[symbol]

        from tests.graph.test_par_extremo_a_extremo import REVERSION_DE_SPREAD

        idea = StrategyIdea(**{**IDEA, "type": "pares",
                               "instruments": ["xauusd", "xagusd"], "timeframe": "4h"})
        params = {"ventana": 100, "umbral_z": 1.5}
        monkeypatch.setattr(ses, "run_optimizer", lambda *a, **k: SimpleNamespace(
            found_plateau=True, best_params=params, best_stop_atr=None,
            plateau_width=0.3, rejection_reason=None, n_trials=25, trials=None,
            probe=SimpleNamespace(n_ok=8, metrics=[1.0] * 8, candidate=None)))

        llamadas = []
        real_bt = ses.run_pair_backtest

        def espia(*a, **k):
            r = real_bt(*a, **k)
            llamadas.append((a, k, r))
            return r

        monkeypatch.setattr(ses, "run_pair_backtest", espia)
        capturado = {}
        self._corta_en_el_estres(monkeypatch, capturado)

        with pytest.raises(_CorteEspia):
            ses._process_idea(idea, _ProveedorPar(), _clientes(_llm_completo()),
                              _memoria(), 1, codigo_existente=REVERSION_DE_SPREAD)

        assert len(llamadas) == 3, "bt_is, bt_oos y el x2"
        (a_is, k_is, r_is), _, (a_x2, k_x2, r_x2) = llamadas
        assert capturado["bt_is"] is r_is and capturado["bt_is_x2"] is r_x2
        assert k_x2.get("cost_multiplier") == 2.0
        assert k_is.get("cost_multiplier", 1.0) == 1.0
        assert "stop_atr" not in k_x2, "el par va sin stop (decisions/0117)"
        # Las dos patas del tramo de ajuste y las cuatro señales de `bt_is`.
        assert a_x2[0] is a_is[0] and a_x2[1] is a_is[1]
        assert all(a_x2[i] is a_is[i] for i in range(2, 6))
        assert a_x2[6:] == a_is[6:] == ("xauusd", "xagusd", "4h")


class TestLasMetricasNoFinitasSonNone:
    """F1 (revisión final): un `nan` o `inf` en el outcome saldría como "nan"
    en el prompt de Mejorador, Aprendiz y mesa en vez de "no disponible"."""

    @pytest.mark.parametrize("valor", [float("nan"), float("inf")])
    def test_sharpe_ajuste(self, monkeypatch, valor):
        from dataclasses import replace

        real_bt = ses.run_backtest
        primera = []

        def espia(*a, **k):
            r = real_bt(*a, **k)
            if not primera:
                primera.append(r)
                return replace(r, sharpe_ratio=valor)
            return r

        monkeypatch.setattr(ses, "run_backtest", espia)
        monkeypatch.setattr(ses, "estres_de_ajuste", lambda *a, **k: MUERE)
        o = ses._process_idea(StrategyIdea(**IDEA), _Proveedor(),
                              _clientes(_llm_completo()), _memoria(), 1)
        assert o.n_trades_is > 0
        assert o.sharpe_ajuste is None

    @pytest.mark.parametrize("valor", [float("nan"), float("inf")])
    def test_ancho_meseta(self, monkeypatch, valor):
        from dataclasses import replace

        real_opt = ses.run_optimizer
        monkeypatch.setattr(ses, "run_optimizer",
                            lambda *a, **k: replace(real_opt(*a, **k), plateau_width=valor))
        monkeypatch.setattr(ses, "estres_de_ajuste", lambda *a, **k: MUERE)
        o = ses._process_idea(StrategyIdea(**IDEA), _Proveedor(),
                              _clientes(_llm_completo()), _memoria(), 1)
        assert o.ancho_meseta is None
