"""Tests del runner de sesión.

Lo que se verifica son las propiedades del flujo, no la opinión de ningún
modelo: que cada idea abandonada registre dónde y por qué, que el Challenger no
dependa del Evaluator, y que una caída aislada no tumbe la sesión entera.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from team_agent.graph.session import (
    DROPPED_AT_CODER,
    DROPPED_AT_GATES,
    DROPPED_AT_OPTIMIZER,
    SessionResult,
    StrategyOutcome,
    TeamClients,
    run_session,
)
from team_agent.backtesting.walk_forward import split_is_oos
from team_agent.schemas.memory import TeamMemory
from team_agent.schemas.strategy import StrategyIdea

SYM, TF = "xauusd", "1h"


class LLMGuion:
    """Devuelve respuestas según qué rol le esté hablando, reconocido por el
    contenido del prompt. Permite guionizar una sesión completa."""

    def __init__(self, **por_rol: str):
        self.por_rol = por_rol
        self.llamadas: list[str] = []

    def complete(self, prompt: str) -> str:
        for marca, rol in (
            ("Abres la sesión", "orchestrator"),
            ("Propón", "researcher"),
            ("Escribe una estrategia", "coder"),
            ("RAZONES PARA RECHAZAR", "challenger"),
            ("Resume esta estrategia", "evaluator"),
            ("Decide si esta estrategia entra", "risk_manager"),
        ):
            if marca in prompt:
                self.llamadas.append(rol)
                return self.por_rol.get(rol, "")
        self.llamadas.append("desconocido")
        return ""


BRIEF = json.dumps({
    "mode": "exploration",
    "context_brief": "El equipo no tiene estrategias.",
    "focus_hint": "buscar reversión en metales",
})

IDEA = {
    "name": "Reversión simple", "source": "self-generated", "type": "mean_reversion",
    "rationale": "vuelve a la media", "entry_condition": "precio bajo la media",
    "exit_condition": "precio sobre la media",
    "instruments": ["xauusd"], "timeframe": TF,
    "risk_profile": "moderate", "regime_fit": ["sideways"], "param_hints": {},
}
IDEAS = json.dumps({"ideas": [IDEA]})

CODIGO = '''```python
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int")}


def indicators(df, periodo):
    media = df["close"].rolling(periodo).mean()
    return pd.DataFrame({"media": media, "distancia": df["close"] - media})


def generate_signals(df, periodo):
    ind = indicators(df, periodo)
    return (ind["distancia"] < 0).fillna(False), (ind["distancia"] > 0).fillna(False)
```'''

CHALLENGER = json.dumps({
    "overfitting_risk": "LOW", "regime_dependency_risk": "LOW",
    "cost_fragility_risk": "LOW", "concentration_risk": "LOW",
    "decay_risk": "LOW", "lookahead_risk": "LOW",
    "overall_verdict": "SUPPORT", "key_argument": "resiste el escrutinio",
})


@pytest.fixture
def split():
    n = 4000
    x = np.arange(n)
    close = 100 + 8 * np.sin(x / 10) + x * 0.002
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    df = pd.DataFrame(
        {"open": close, "high": close + 0.4, "low": close - 0.4,
         "close": close, "volume": np.ones(n)},
        index=idx,
    )
    return split_is_oos(df, 0.5, embargo_bars=40)


class ProveedorFalso:
    """Devuelve siempre el mismo split, para cualquier instrumento.

    Aqui se prueba el runner, no la carga de datos: lo que importa es que
    `_process_idea` pida los datos POR IDEA en vez de recibirlos de la sesion.
    """

    def __init__(self, split):
        self._split = split
        self.pedidos: list[tuple[str, str]] = []

    def get(self, symbol, timeframe):
        self.pedidos.append((symbol, timeframe))
        return self._split


@pytest.fixture
def datos(split):
    return ProveedorFalso(split)


def clientes(llm) -> TeamClients:
    return TeamClients(
        orchestrator=llm, researcher=llm, coder=llm,
        evaluator=llm, challenger=llm, risk_manager=llm,
    )


class TestCaidasRegistradas:
    """Una idea puede caerse en cualquier punto. Cada caída registra dónde y
    por qué: la proporción por equipo es un dato del análisis."""

    def test_registra_la_caida_en_el_coder(self, datos):
        llm = LLMGuion(orchestrator=BRIEF, researcher=IDEAS, coder="esto no es código")
        r = run_session("kimi", 1, TeamMemory(team_name="kimi"), clientes(llm), datos,
                        n_ideas=1)
        assert r.dropped_at(DROPPED_AT_CODER) == 1
        assert r.outcomes[0].reason

    def test_una_caida_no_tumba_la_sesion(self, datos):
        """La sesión termina y devuelve lo que consiguió."""
        llm = LLMGuion(orchestrator=BRIEF, researcher=IDEAS, coder="roto")
        r = run_session("kimi", 1, TeamMemory(team_name="kimi"), clientes(llm), datos,
                        n_ideas=1)
        assert isinstance(r, SessionResult)
        assert r.ideas_generated == 1
        assert r.approved == []


class TestMetricasDeSesion:
    def test_arrastra_las_metricas_del_researcher(self, datos):
        llm = LLMGuion(orchestrator=BRIEF, researcher=IDEAS, coder="roto")
        r = run_session("kimi", 1, TeamMemory(team_name="kimi"), clientes(llm), datos,
                        n_ideas=1)
        assert r.ideas_generated == 1
        assert 0.0 <= r.web_ratio <= 1.0

    def test_estampa_el_hash_de_configuracion(self, datos):
        llm = LLMGuion(orchestrator=BRIEF, researcher=IDEAS, coder="roto")
        r = run_session("kimi", 1, TeamMemory(team_name="kimi"), clientes(llm), datos,
                        n_ideas=1)
        assert len(r.config_sha) == 64

    def test_el_modo_lo_fija_la_regla_no_el_modelo(self, datos):
        """Sesión 1 con memoria vacía: exploración, diga lo que diga el modelo."""
        brief_mentiroso = json.dumps({
            "mode": "exploitation", "context_brief": "x", "focus_hint": "y",
        })
        llm = LLMGuion(orchestrator=brief_mentiroso, researcher=IDEAS, coder="roto")
        r = run_session("kimi", 1, TeamMemory(team_name="kimi"), clientes(llm), datos,
                        n_ideas=1)
        assert r.mode == "exploration"


class TestMemoriaActualizada:
    def test_avanza_los_contadores(self, datos):
        memoria = TeamMemory(team_name="kimi")
        llm = LLMGuion(orchestrator=BRIEF, researcher=IDEAS, coder="roto")
        run_session("kimi", 1, memoria, clientes(llm), datos, n_ideas=1)
        assert memoria.total_sessions == 1
        assert memoria.total_ideas_generated == 1

    def test_una_idea_vetada_deja_registro_con_scope(self, datos):
        """El veto es de la combinación concreta, nunca de una familia."""
        memoria = TeamMemory(team_name="kimi")
        llm = LLMGuion(
            orchestrator=BRIEF, researcher=IDEAS, coder=CODIGO,
            challenger=CHALLENGER, evaluator="Resultado mediocre.",
            risk_manager=json.dumps({
                "decision": "VETO", "reason": "el edge es marginal",
                "veto_scope": None, "position_size_hint": 0,
            }),
        )
        run_session("kimi", 1, memoria, clientes(llm), datos, n_ideas=1)
        if memoria.vetoed_strategies:
            veto = memoria.vetoed_strategies[0]
            assert veto.scope.get("symbol") == SYM
            assert veto.scope.get("timeframe") == TF
            assert veto.idea_signature


class TestOrdenDeLosRoles:
    def test_el_challenger_corre_antes_del_evaluator(self, datos):
        """Ambos parten de la misma evidencia; el Challenger no ve la
        narrativa del Evaluator (decisions/0023)."""
        llm = LLMGuion(
            orchestrator=BRIEF, researcher=IDEAS, coder=CODIGO,
            challenger=CHALLENGER, evaluator="Narrativa del evaluador.",
            risk_manager=json.dumps({
                "decision": "VETO", "reason": "x", "veto_scope": None,
                "position_size_hint": 0,
            }),
        )
        run_session("kimi", 1, TeamMemory(team_name="kimi"), clientes(llm), datos,
                    n_ideas=1)
        if "challenger" in llm.llamadas and "evaluator" in llm.llamadas:
            assert llm.llamadas.index("challenger") < llm.llamadas.index("evaluator")

    def test_empieza_por_el_orquestador(self, datos):
        llm = LLMGuion(orchestrator=BRIEF, researcher=IDEAS, coder="roto")
        run_session("kimi", 1, TeamMemory(team_name="kimi"), clientes(llm), datos,
                    n_ideas=1)
        assert llm.llamadas[0] == "orchestrator"
        assert llm.llamadas[1] == "researcher"


class TestResumenDeResultados:
    def test_calcula_la_tasa_de_aprobacion(self):
        r = SessionResult(team="kimi", session_number=1, mode="exploration",
                          ideas_generated=10)
        r.outcomes = [StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id=f"s{i}",
                                      approved=i < 3) for i in range(10)]
        assert r.approval_rate == pytest.approx(0.3)

    def test_sin_ideas_no_divide_por_cero(self):
        assert SessionResult(team="k", session_number=1, mode="exploration").approval_rate == 0.0

    def test_cuenta_las_caidas_por_etapa(self):
        r = SessionResult(team="k", session_number=1, mode="exploration")
        r.outcomes = [
            StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id="a",
                            dropped_at=DROPPED_AT_CODER),
            StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id="b",
                            dropped_at=DROPPED_AT_OPTIMIZER),
            StrategyOutcome(idea=StrategyIdea(**IDEA), strategy_id="c",
                            dropped_at=DROPPED_AT_GATES),
        ]
        assert r.dropped_at(DROPPED_AT_CODER) == 1
        assert r.dropped_at(DROPPED_AT_OPTIMIZER) == 1
        assert r.dropped_at(DROPPED_AT_GATES) == 1


class TestAnotarEnMemoria:
    def test_anota_vetos_y_aprobadas_en_orden_de_idea(self):
        from datetime import date
        from team_agent.graph.session import anotar_en_memoria
        from team_agent.schemas.memory import ApprovedStrategy, VetoRecord

        idea = StrategyIdea(**IDEA)
        veto = VetoRecord(id="v1", strategy_name="a", strategy_type="mean_reversion",
                          scope={}, veto_reason="x", veto_date=date.today(), session_number=1)
        aprobada = ApprovedStrategy(
            id="s1", name="b", source="self-generated", type="mean_reversion",
            idea_signature="f", symbol="xauusd", timeframe="1h", code="", best_params={},
            insample_sharpe=1.0, outsample_sharpe=1.0, sharpe_ratio=1.0, sortino_ratio=1.0,
            max_drawdown=-0.1, n_trades_is=60, n_trades_oos=60, approved_date=date.today(),
            status="ACTIVE")
        o1 = StrategyOutcome(idea=idea, strategy_id="s0", veto_record=veto)
        o2 = StrategyOutcome(idea=idea, strategy_id="s1", approved=True, approved_record=aprobada)
        memoria = TeamMemory(team_name="t")

        anotar_en_memoria([o1, o2], memoria)

        assert [v.id for v in memoria.vetoed_strategies] == ["v1"]
        assert [s.id for s in memoria.active_strategies] == ["s1"]

    def test_los_alias_publicos_son_las_mismas_funciones(self):
        import mesa.sesion
        from team_agent.graph import session as s
        assert s.procesar_idea is s._process_idea
        assert s.rehacer_portfolio is s._rehacer_portfolio
        # decisions/0149: un único cierre de memoria para los dos brazos.
        assert mesa.sesion.cerrar_memoria is s.cerrar_memoria


class TestMetricasDeAjusteEnElOutcome:
    """Hasta decisions/0144 el Mejorador y el Aprendiz veían siempre
    "no disponible": los campos no existían en la dataclass."""

    def _idea(self):
        return StrategyIdea(
            name="Reversión simple", source="self-generated", type="mean_reversion",
            rationale="vuelve a la media", entry_condition="precio bajo la media",
            exit_condition="precio sobre la media", instruments=["xauusd"],
            timeframe="1h", risk_profile="moderate", regime_fit=["sideways"],
            param_hints={})

    def test_el_outcome_lleva_sharpe_meseta_y_parametros(self):
        """Una idea que recorre `_process_idea` entera, con los tres modelos de
        juicio guionizados: lo que se mira es el outcome que vuelve."""
        from team_agent.graph import session as ses
        from tests.graph.test_debate_en_sesion import (
            CHALLENGER_R1_JSON, CODIGO, RIESGO_JSON, _LLMPorRol, _Proveedor,
            _clientes, _memoria)

        llm = _LLMPorRol({"coder": CODIGO, "challenger_r1": CHALLENGER_R1_JSON,
                          "evaluator_r1": "resiste el doble de costes",
                          "risk_manager": RIESGO_JSON})
        o = ses._process_idea(self._idea(), _Proveedor(), _clientes(llm), _memoria(), 1)

        assert o.ancho_meseta is not None and 0.0 <= o.ancho_meseta <= 1.0
        assert isinstance(o.parametros, dict) and "periodo" in o.parametros
        # Del tramo de AJUSTE, no del de evaluación.
        assert o.sharpe_ajuste is not None
        assert math.isfinite(o.sharpe_ajuste)  # no es nan

    def test_una_caida_en_el_optimizador_conserva_la_meseta_y_el_candidato(self, monkeypatch):
        """El Mejorador necesita el candidato justo cuando el optimizador lo
        rechazó por borde o por entorno frágil: es el caso diagnosticable."""
        from team_agent.agents.optimizer import NeighbourhoodProbe, OptimizerResult
        from team_agent.graph import session as ses
        from tests.graph.test_debate_en_sesion import (
            CODIGO, _LLMPorRol, _Proveedor, _clientes, _memoria)

        probe = NeighbourhoodProbe(candidate={"periodo": 12}, metrics=[0.1, -0.2],
                                   n_ok=1, at_boundary=False)
        falso = OptimizerResult(best_params=None, trials=pd.DataFrame(), n_trials=25,
                                plateau_width=0.06, seed=1, probe=probe)
        monkeypatch.setattr(ses, "run_optimizer", lambda *a, **k: falso)

        o = ses._process_idea(
            self._idea(), _Proveedor(), _clientes(_LLMPorRol({"coder": CODIGO})),
            _memoria(), 1)

        assert o.dropped_at == DROPPED_AT_OPTIMIZER
        assert o.ancho_meseta == pytest.approx(0.06)
        assert o.parametros == {"periodo": 12}
        assert o.sharpe_ajuste is None  # no se llegó a correr ningún backtest


class TestElWalkForwardLlegaAlInforme:
    """`wf_window_pnls` existía desde el principio y nadie lo rellenaba: las
    cuatro columnas del walk-forward están vacías en todas las sesiones previas."""

    def test_el_walk_forward_llega_al_informe(self, monkeypatch):
        from team_agent.config import gates
        from team_agent.graph import session as ses
        from tests.graph.test_debate_en_sesion import (
            CODIGO, _LLMPorRol, _Proveedor, _clientes, _memoria)

        class _CorteEspia(Exception):
            pass

        capturado = {}

        def espia(inp):
            capturado["wf"] = inp.wf_window_pnls
            raise _CorteEspia

        monkeypatch.setattr(ses, "run_validation", espia)
        idea = StrategyIdea(
            name="Reversión simple", source="self-generated", type="mean_reversion",
            rationale="vuelve a la media", entry_condition="precio bajo la media",
            exit_condition="precio sobre la media", instruments=["xauusd"],
            timeframe="1h", risk_profile="moderate", regime_fit=["sideways"],
            param_hints={})

        with pytest.raises(_CorteEspia):
            ses._process_idea(idea, _Proveedor(),
                              _clientes(_LLMPorRol({"coder": CODIGO})), _memoria(), 1)

        assert capturado["wf"] is not None
        assert len(capturado["wf"]) == gates.WF_VENTANAS_AJUSTE == 4
        assert sum(len(v) for v in capturado["wf"]) > 0
