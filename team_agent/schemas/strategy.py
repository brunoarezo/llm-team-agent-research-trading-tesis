"""Contratos de datos entre Researcher, Coder y Optimizer.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md, secciones
4.[2] RESEARCHER, 4.[3] CODER y 4.[4] OPTIMIZER.
"""

from pydantic import BaseModel


class StrategyIdea(BaseModel):
    name: str
    source: str  # URL o "self-generated"
    type: str  # momentum / mean_reversion / value / macro / sentiment
    rationale: str
    entry_condition: str
    exit_condition: str
    # Sobre qué instrumentos del universo tiene sentido esta idea. Se valida
    # contra `config/universe.py` y decide sobre qué datos se backtestea: antes
    # el instrumento lo fijaba la sesión y una idea de futuros del VIX se
    # evaluaba sobre oro (decisions/0036).
    instruments: list[str]
    timeframe: str  # uno de config/mercado_disponible.TIMEFRAMES
    risk_profile: str  # "conservative" / "moderate" / "aggressive"
    regime_fit: list[str]  # ["bull"] / ["bear"] / ["bull", "sideways"]
    param_hints: dict  # ej. {"rsi_period": [10, 20, 30]}


class CoderOutput(BaseModel):
    strategy_idea: StrategyIdea
    code: str
    param_space: dict  # {param: (min, max, "int" | "float")}
    compilation_status: str  # "success" / "failed_after_retries"
    retry_count: int


class OptimizerOutput(BaseModel):
    strategy_idea: StrategyIdea
    code: str
    best_params: dict
    insample_sharpe: float
    outsample_sharpe: float
    n_trials_run: int
    overfitting_flag: bool
