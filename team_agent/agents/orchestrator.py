"""[1] Orchestrator — abre la sesión y orienta al resto del equipo.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[1].

NO EJECUTA ANÁLISIS PROPIOS
    MetaGPT y AutoGen coinciden en que el agente que coordina rinde peor cuando
    se le carga además con tareas de análisis: su función es decidir *cuándo*
    pasar al siguiente rol y *qué* contexto pasarle, no resolver el problema.

QUÉ ES DETERMINISTA Y QUÉ VARÍA ENTRE EQUIPOS
    El **modo** —exploración o explotación— sale de una regla fija sobre el
    estado del portfolio. Es deliberado: si cada modelo decidiera cuándo
    explorar, los equipos no estarían recorriendo el mismo experimento y las
    diferencias mezclarían estrategia de búsqueda con calidad de estrategias.

    Lo que sí produce el modelo es la **orientación**: el resumen del estado y
    hacia dónde mirar. Ahí es donde el rol diferencia a un equipo de otro.

    Es el mismo reparto que en el Evaluator: los números los pone el código, el
    juicio lo pone el modelo.
"""

from __future__ import annotations

from team_agent.agents.coder import LLMClient
from team_agent.llm.structured import ask_structured
from team_agent.schemas.memory import TeamMemory
from team_agent.schemas.orchestrator import OrchestratorInput, OrchestratorOutput

# Sesiones iniciales que siempre exploran: sin base aprobada no hay nada que
# explotar.
WARMUP_SESSIONS = 3

# Estrategias aprobadas por debajo de las cuales el portfolio es demasiado
# pequeño para refinarlo.
MIN_APPROVED_TO_EXPLOIT = 5

# Sharpe rodante por debajo del cual conviene volver a explorar aunque haya
# base: lo que hay no está funcionando.
EXPLOIT_SHARPE_FLOOR = 0.3


class OrchestratorBrief(OrchestratorOutput):
    """Lo que se le pide al modelo: solo la parte narrativa.

    `mode` se hereda pero lo fija el código, no el modelo.
    """


def decide_mode(
    session_number: int, n_approved: int, portfolio_sharpe_rolling: float | None
) -> str:
    """Regla fija, idéntica para los cuatro equipos.

    Explora cuando no hay base suficiente o cuando la que hay no rinde; explota
    cuando hay un portfolio que merece refinarse.
    """
    if session_number <= WARMUP_SESSIONS or n_approved < MIN_APPROVED_TO_EXPLOIT:
        return "exploration"
    if portfolio_sharpe_rolling is None or portfolio_sharpe_rolling < EXPLOIT_SHARPE_FLOOR:
        return "exploration"
    return "exploitation"


def portfolio_summary(memory: TeamMemory) -> str:
    """Estado del universo de estrategias, en cifras."""
    activas = len(memory.active_strategies)
    dormantes = len(memory.dormant_strategies)
    vetadas = len(memory.vetoed_strategies)

    if not (activas or dormantes or vetadas):
        return "  El equipo no ha evaluado ninguna estrategia todavía."

    tipos = {}
    for s in memory.active_strategies + memory.dormant_strategies:
        tipos[s.type] = tipos.get(s.type, 0) + 1
    reparto = ", ".join(f"{t}: {n}" for t, n in sorted(tipos.items())) or "ninguna aprobada"

    return f"""  Activas: {activas}   Dormantes: {dormantes}   Vetadas: {vetadas}
  Reparto por tipo: {reparto}
  Tasa de aprobación acumulada: {memory.approval_rate:.0%} sobre {memory.total_ideas_generated} ideas
  Sesiones completadas: {memory.total_sessions}"""


def build_prompt(input_data: OrchestratorInput, mode: str) -> str:
    """Idéntico para los cuatro equipos (decisions/0004)."""
    explicacion = (
        "El modo es EXPLORACIÓN: hace falta ampliar el universo de estrategias."
        if mode == "exploration"
        else "El modo es EXPLOTACIÓN: el portfolio funciona y conviene refinar lo que hay."
    )
    regimen = (
        f"  Régimen de mercado detectado: {input_data.market_regime}"
        if input_data.market_regime
        else "  No hay detección de régimen disponible en esta sesión."
    )

    return f"""Abres la sesión {input_data.session_number} del equipo. Tu tarea es
orientar al resto, no analizar el mercado ni proponer estrategias.

ESTADO DEL EQUIPO
{portfolio_summary(input_data.team_memory)}
{regimen}
  Sharpe rodante del portfolio: {input_data.portfolio_sharpe_rolling:.2f}

{explicacion}

Escribe dos cosas:

  `context_brief`: dos o tres frases sobre en qué punto está el equipo, para que
  quien busque ideas entienda el contexto. Apóyate en las cifras de arriba.

  `focus_hint`: una indicación concreta de hacia dónde mirar en esta sesión.
  Si el reparto por tipo está desequilibrado, o hay clases de activo sin cubrir,
  dilo. Evita generalidades como "buscar buenas estrategias".

No decidas el modo: ya está fijado."""


def run_orchestrator(input_data: OrchestratorInput, llm: LLMClient) -> OrchestratorOutput:
    """Fija el modo por regla y pide al modelo solo la orientación."""
    n_approved = len(input_data.team_memory.active_strategies) + len(
        input_data.team_memory.dormant_strategies
    )
    mode = decide_mode(
        input_data.session_number, n_approved, input_data.portfolio_sharpe_rolling
    )

    resultado = ask_structured(llm, build_prompt(input_data, mode), OrchestratorBrief)

    if not resultado.ok:
        # Sin orientación la sesión puede continuar: el modo, que es lo que
        # gobierna el flujo, ya está decidido por regla.
        return OrchestratorOutput(
            mode=mode,
            context_brief=portfolio_summary(input_data.team_memory),
            focus_hint="sin orientación del modelo en esta sesión",
        )

    return OrchestratorOutput(
        mode=mode,  # el del código, no el que haya escrito el modelo
        context_brief=resultado.value.context_brief,
        focus_hint=resultado.value.focus_hint,
    )
