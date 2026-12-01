"""Contrato de datos del Orchestrator.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md, sección
4.[1] ORCHESTRATOR.
"""

from pydantic import BaseModel

from team_agent.schemas.memory import TeamMemory


class OrchestratorInput(BaseModel):
    team_memory: TeamMemory
    market_regime: str | None = None  # "bull" / "bear" / "sideways" (si ML #1 activo)
    session_number: int
    portfolio_sharpe_rolling: float


class OrchestratorOutput(BaseModel):
    mode: str  # "exploration" | "exploitation"
    context_brief: str
    focus_hint: str
