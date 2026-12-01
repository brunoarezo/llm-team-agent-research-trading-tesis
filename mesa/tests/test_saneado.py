"""La única frontera entre el laboratorio y el modelo. Nada del tramo de
evaluación puede cruzarla (decisions/0049, 0126)."""
import json

import pytest
from pydantic import ValidationError

from mesa.saneado import ResultadoLaboratorio, decision_de, sanear, sin_envio
from team_agent.graph.session import (
    DROPPED_AT_CODER, DROPPED_AT_ERROR, DROPPED_AT_GATES, DROPPED_AT_OPTIMIZER, StrategyOutcome)
from team_agent.schemas.strategy import StrategyIdea

IDEA = StrategyIdea(
    name="x", source="self-generated", type="mean_reversion", rationale="r",
    entry_condition="e", exit_condition="s", instruments=["xauusd"], timeframe="1h",
    risk_profile="moderate", regime_fit=["sideways"], param_hints={})

CENTINELAS = ("7777", "0.0431", "0.5231", "3.1415")


def _vetada():
    o = StrategyOutcome(idea=IDEA, strategy_id="MEAN_xauusd_1h_abc", n_trades_is=88, n_trades_oos=7777)
    o.dropped_at = DROPPED_AT_GATES
    o.reason = "DSR 0.0431 por debajo del umbral; monkey p=0.5231; Sharpe -3.1415 al doble de costes"
    o.challenger_verdict = "STRONG_REJECT"
    return o


class TestAntiFuga:
    def test_ningun_centinela_del_tramo_de_evaluacion_cruza(self):
        o = _vetada()
        o.sharpe_ajuste, o.ancho_meseta, o.parametros = 1.2, 0.3, {"p": 5}
        r = sanear(o, 10)
        texto = r.model_dump_json()
        for c in CENTINELAS:
            assert c not in texto
        assert r.motivo == "descartada en la evaluación"
        assert r.decision == "vetada"
        assert r.operaciones_ajuste == 88

    def test_conjunto_exacto_de_campos(self):
        assert set(ResultadoLaboratorio.model_fields) == {
            "strategy_id", "decision", "motivo", "sharpe_ajuste", "operaciones_ajuste",
            "ancho_meseta", "parametros", "sharpe_ajuste_costes_x2",
            "ratio_coste_expectancy", "dsr_ajuste", "envios_restantes"}

    def test_no_admite_campos_extra(self):
        with pytest.raises(ValidationError):
            ResultadoLaboratorio(strategy_id="s", decision="vetada", motivo="m",
                                 envios_restantes=1, n_trades_oos=5)

    def test_un_motivo_del_ajuste_pasa_entero(self):
        o = StrategyOutcome(idea=IDEA, strategy_id="MEAN_xauusd_1h_abc")
        o.dropped_at, o.reason = DROPPED_AT_OPTIMIZER, "ninguna configuración resultó rentable en el tramo de ajuste"
        r = sanear(o, 3)
        assert r.decision == "caida_en_optimizador"
        assert "rentable" in r.motivo
        assert r.sharpe_ajuste is None


class TestDecision:
    @pytest.mark.parametrize("etapa, esperado", [
        (DROPPED_AT_CODER, "caida_en_coder"),
        (DROPPED_AT_OPTIMIZER, "caida_en_optimizador"),
        (DROPPED_AT_GATES, "vetada"),
        (DROPPED_AT_ERROR, "error"),
        (None, "vetada"),
    ])
    def test_mapa_de_etapas(self, etapa, esperado):
        o = StrategyOutcome(idea=IDEA, strategy_id="s")
        o.dropped_at = etapa
        assert decision_de(o) == esperado

    def test_aprobada(self):
        o = StrategyOutcome(idea=IDEA, strategy_id="s", approved=True)
        assert decision_de(o) == "aprobada"

    def test_un_error_solo_expone_el_tipo(self):
        o = StrategyOutcome(idea=IDEA, strategy_id="ERROR_3")
        o.dropped_at, o.reason = DROPPED_AT_ERROR, "KeyError: 'sharpe_oos 7777'"
        r = sanear(o, 2)
        assert r.motivo == "error del andamiaje: KeyError"
        assert "7777" not in r.model_dump_json()


class TestSinEnvio:
    def test_no_lleva_strategy_id(self):
        r = sin_envio("duplicada", "ya evaluada en esta sesión o en una anterior", 5)
        assert r.strategy_id is None and r.envios_restantes == 5
        assert json.loads(r.model_dump_json())["decision"] == "duplicada"


class TestPorEtapa:
    def test_un_fallo_del_coder_pasa_entero(self):
        """El Forense de la mesa recibe 2 de cada 3 casos con motivo oculto;
        los del Coder no tienen por qué serlo (decisions/0142)."""
        o = StrategyOutcome(idea=IDEA, strategy_id="MEAN_xauusd_1h_abc")
        o.dropped_at = DROPPED_AT_CODER
        o.reason = "Contrato incumplido:\n  - generate_signals acepta ['n'] pero PARAM_SPACE declara ['periodo']"
        r = sanear(o, 3)
        assert r.decision == "caida_en_coder"
        assert r.motivo == o.reason

    def test_un_motivo_sin_marca_tambien_pasa_entero_por_la_etapa(self):
        """A diferencia del test de arriba, este motivo no calza con ninguna
        marca de `motivos.py`: si `sanear` dejara de pasar `etapa=`, caería a
        OCULTO y este test lo detectaría (a diferencia del de arriba, que
        pasaría igual por la marca "contrato incumplido")."""
        o = StrategyOutcome(idea=IDEA, strategy_id="MEAN_xauusd_1h_abd")
        o.dropped_at = DROPPED_AT_CODER
        o.reason = "algo que nadie previó en el coder"
        r = sanear(o, 3)
        assert r.decision == "caida_en_coder"
        assert r.motivo == o.reason


class TestLasMetricasVienenDelOutcome:
    """Antes se leían de la base con tres SELECT bajo el candado del store;
    ahora viajan en el outcome (decisions/0144)."""

    def test_las_metricas_vienen_del_outcome(self):
        o = StrategyOutcome(idea=IDEA, strategy_id="MEAN_xauusd_1h_abc", n_trades_is=90)
        o.dropped_at, o.reason = DROPPED_AT_GATES, "sin meseta: solo el 4% de la malla supera el piso"
        o.sharpe_ajuste, o.ancho_meseta, o.parametros = 1.1, 0.04, {"periodo": 12}
        o.sharpe_ajuste_costes_x2, o.ratio_coste_expectancy = -0.31, 0.62
        o.dsr_ajuste = 0.81

        r = sanear(o, 4)

        assert r.sharpe_ajuste == 1.1
        assert r.ancho_meseta == 0.04
        assert r.parametros == {"periodo": 12}
        assert r.sharpe_ajuste_costes_x2 == -0.31
        assert r.ratio_coste_expectancy == 0.62
        assert r.dsr_ajuste == 0.81
        assert "sin meseta" in r.motivo, "el motivo del ajuste pasa entero"

    def test_ya_no_hay_metricas_de_ajuste(self):
        import mesa.saneado as s
        assert not hasattr(s, "MetricasDeAjuste")


class TestTextoLibreDelRiskManager:
    def test_un_motivo_del_risk_manager_consultado_sale_oculto(self):
        """I1: el texto libre del modelo puede llevar una marca vieja
        ("resultó rentable") junto a cifras del tramo de evaluación."""
        o = StrategyOutcome(idea=IDEA, strategy_id="MEAN_xauusd_1h_abc")
        o.dropped_at = DROPPED_AT_GATES
        o.reason = "ninguna variante resultó rentable: Sharpe OOS 0.5231"
        o.risk_manager_consulted = True
        r = sanear(o, 3)
        assert r.motivo == "descartada en la evaluación"


def test_celda_saturada_es_una_decision_sin_envio():
    r = sin_envio("celda_saturada", "celda saturada", 3)
    assert r.decision == "celda_saturada" and r.strategy_id is None and r.envios_restantes == 3
