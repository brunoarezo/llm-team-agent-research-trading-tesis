"""Tests del Orchestrator.

Lo que importa verificar es el reparto: el modo lo fija una regla idéntica para
los cuatro equipos —si cada modelo decidiera cuándo explorar, los equipos no
estarían recorriendo el mismo experimento— y solo la orientación la escribe el
modelo.
"""

import json
from datetime import date

import pytest

from team_agent.agents.orchestrator import (
    EXPLOIT_SHARPE_FLOOR,
    MIN_APPROVED_TO_EXPLOIT,
    WARMUP_SESSIONS,
    build_prompt,
    decide_mode,
    portfolio_summary,
    run_orchestrator,
)
from team_agent.schemas.memory import ApprovedStrategy, TeamMemory
from team_agent.schemas.orchestrator import OrchestratorInput

BRIEF = json.dumps({
    "mode": "exploitation",  # el modelo propone uno; el código debe ignorarlo
    "context_brief": "El equipo tiene ocho estrategias activas.",
    "focus_hint": "faltan estrategias de ruptura en energía",
})


class LLMFalso:
    def __init__(self, *respuestas: str):
        self.respuestas = list(respuestas)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.respuestas[min(len(self.prompts) - 1, len(self.respuestas) - 1)]


def aprobada(tipo="momentum"):
    return ApprovedStrategy(
        id=f"s-{tipo}", name="x", source="y", type=tipo, idea_signature=f"sig-{tipo}", symbol="xauusd", timeframe="1h",
        code="", best_params={}, insample_sharpe=0.8, outsample_sharpe=0.6,
        sharpe_ratio=0.6, sortino_ratio=1.0, max_drawdown=-0.1,
        n_trades_is=200, n_trades_oos=150, approved_date=date(2026, 1, 1), status="ACTIVE",
    )


def entrada(session=5, aprobadas=8, sharpe=0.8, regimen=None):
    memoria = TeamMemory(
        team_name="kimi",
        active_strategies=[aprobada() for _ in range(aprobadas)],
        total_ideas_generated=100, total_approved=aprobadas, total_sessions=session - 1,
    )
    return OrchestratorInput(
        team_memory=memoria, market_regime=regimen,
        session_number=session, portfolio_sharpe_rolling=sharpe,
    )


class TestModoDeterminista:
    """La regla es un control del experimento, no una decisión del modelo."""

    def test_las_primeras_sesiones_siempre_exploran(self):
        for s in range(1, WARMUP_SESSIONS + 1):
            assert decide_mode(s, n_approved=50, portfolio_sharpe_rolling=2.0) == "exploration"

    def test_sin_base_suficiente_explora(self):
        assert decide_mode(10, MIN_APPROVED_TO_EXPLOIT - 1, 2.0) == "exploration"

    def test_con_base_pero_mal_rendimiento_explora(self):
        assert decide_mode(10, 20, EXPLOIT_SHARPE_FLOOR - 0.01) == "exploration"

    def test_con_base_y_buen_rendimiento_explota(self):
        assert decide_mode(10, 20, EXPLOIT_SHARPE_FLOOR + 0.01) == "exploitation"

    def test_sin_sharpe_conocido_explora(self):
        """Ausencia de dato no es evidencia de buen rendimiento."""
        assert decide_mode(10, 20, None) == "exploration"

    def test_el_modelo_no_puede_cambiar_el_modo(self):
        """El JSON del modelo dice 'exploitation'; la sesión 1 debe explorar."""
        r = run_orchestrator(entrada(session=1), LLMFalso(BRIEF))
        assert r.mode == "exploration"

    def test_el_prompt_le_dice_que_no_decida_el_modo(self):
        prompt = build_prompt(entrada(), "exploration")
        assert "No decidas el modo" in prompt


class TestOrientacion:
    def test_toma_la_narrativa_del_modelo(self):
        r = run_orchestrator(entrada(), LLMFalso(BRIEF))
        assert r.context_brief == "El equipo tiene ocho estrategias activas."
        assert r.focus_hint == "faltan estrategias de ruptura en energía"

    def test_si_el_modelo_falla_la_sesion_continua(self):
        """El modo, que gobierna el flujo, ya está decidido por regla."""
        r = run_orchestrator(entrada(session=1), LLMFalso("no es json"))
        assert r.mode == "exploration"
        assert r.focus_hint

    def test_pide_concrecion_y_desaconseja_generalidades(self):
        assert "Evita generalidades" in build_prompt(entrada(), "exploration")


class TestResumenDelPortfolio:
    def test_lo_dice_cuando_no_hay_nada_evaluado(self):
        assert "no ha evaluado ninguna" in portfolio_summary(TeamMemory(team_name="kimi"))

    def test_reparte_por_tipo(self):
        memoria = TeamMemory(
            team_name="kimi",
            active_strategies=[aprobada("momentum"), aprobada("momentum")],
            dormant_strategies=[aprobada("breakout")],
        )
        resumen = portfolio_summary(memoria)
        assert "momentum: 2" in resumen
        assert "breakout: 1" in resumen

    def test_incluye_la_tasa_de_aprobacion(self):
        assert "Tasa de aprobación" in portfolio_summary(entrada().team_memory)


class TestRegimen:
    def test_lo_incluye_si_esta_disponible(self):
        assert "bull" in build_prompt(entrada(regimen="bull"), "exploitation")

    def test_dice_que_falta_si_no_lo_hay(self):
        assert "No hay detección de régimen" in build_prompt(entrada(), "exploitation")
