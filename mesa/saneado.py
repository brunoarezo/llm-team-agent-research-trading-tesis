"""La única frontera entre el laboratorio y el modelo.

Todo lo que el Líder o el Forense ven de una estrategia juzgada pasa por
`sanear`. Reutiliza `motivo_para_el_equipo` (decisions/0049): lo medido sobre
el tramo de ajuste o sobre el código pasa; lo medido sobre el tramo de
evaluación se resume en "descartada en la evaluación".
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from team_agent.agents.motivos import motivo_para_el_equipo
from team_agent.graph.session import (
    DROPPED_AT_CODER, DROPPED_AT_ERROR, DROPPED_AT_OPTIMIZER)

Decision = Literal[
    "aprobada", "vetada", "caida_en_coder", "caida_en_optimizador", "error",
    "duplicada", "fuera_del_universo", "idea_invalida", "presupuesto_agotado",
    "celda_saturada"]


class ResultadoLaboratorio(BaseModel):
    """Lo que vuelve al Líder. `extra="forbid"` y campos enumerados: añadir un
    campo exige pasar por aquí y por el test de conjunto exacto."""

    model_config = ConfigDict(extra="forbid")

    strategy_id: str | None
    decision: Decision
    motivo: str
    sharpe_ajuste: float | None = None
    operaciones_ajuste: int | None = None
    ancho_meseta: float | None = None
    parametros: dict | None = None
    # El gate de costes del tramo de ajuste (decisions/0143). Es lo que le
    # permite al Forense distinguir "el edge es fino" de "no hay edge".
    sharpe_ajuste_costes_x2: float | None = None
    ratio_coste_expectancy: float | None = None
    # El DSR del tramo de ajuste (decisions/0163): cuánto del Sharpe sobrevive
    # a haber elegido el mejor de los ensayos.
    dsr_ajuste: float | None = None
    envios_restantes: int


def decision_de(outcome) -> Decision:
    if outcome.approved:
        return "aprobada"
    return {
        DROPPED_AT_CODER: "caida_en_coder",
        DROPPED_AT_OPTIMIZER: "caida_en_optimizador",
        DROPPED_AT_ERROR: "error",
    }.get(outcome.dropped_at, "vetada")


def sanear(outcome, restantes: int) -> ResultadoLaboratorio:
    """Todo lo que vuelve al modelo sale del outcome.

    Hasta decisions/0144 las métricas del tramo de ajuste se leían de la base
    con tres `SELECT` bajo el candado del store, porque `StrategyOutcome` no
    las llevaba. Ahora las lleva, y una sola fuente significa que un campo
    nuevo no puede quedarse en `None` por haber olvidado una consulta.
    """
    decision = decision_de(outcome)
    if decision == "error":
        # `reason` es "Tipo: mensaje"; el mensaje puede llevar cualquier cosa.
        tipo = (outcome.reason or "Exception").split(":", 1)[0].strip()
        motivo = f"error del andamiaje: {tipo}"
    elif decision == "aprobada":
        motivo = "aprobada por el laboratorio"
    else:
        motivo = motivo_para_el_equipo(
            outcome.reason, etapa=outcome.dropped_at,
            texto_libre=getattr(outcome, "risk_manager_consulted", False))
    return ResultadoLaboratorio(
        strategy_id=outcome.strategy_id,
        decision=decision,
        motivo=motivo,
        sharpe_ajuste=outcome.sharpe_ajuste,
        operaciones_ajuste=outcome.n_trades_is or None,
        ancho_meseta=outcome.ancho_meseta,
        parametros=outcome.parametros,
        sharpe_ajuste_costes_x2=outcome.sharpe_ajuste_costes_x2,
        ratio_coste_expectancy=outcome.ratio_coste_expectancy,
        dsr_ajuste=outcome.dsr_ajuste,
        envios_restantes=restantes,
    )


def sin_envio(decision: Decision, motivo: str, restantes: int) -> ResultadoLaboratorio:
    """Una llamada que no llegó al laboratorio y no gastó presupuesto."""
    return ResultadoLaboratorio(strategy_id=None, decision=decision, motivo=motivo,
                                envios_restantes=restantes)
