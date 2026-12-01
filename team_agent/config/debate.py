"""Modos de debate del trío de evaluación: el eje que declara 0095.

QUÉ RESUELVE
    El Challenger dispara una vez y nadie le contesta, y su `STRONG_REJECT`
    veta sin que el Risk Manager llegue a consultarse. Es la desviación con más
    respaldo en contra de todo el diseño: TradingAgents, HedgeAgents y
    TrustTrade coinciden en que el debate adversarial mejora la decisión.

POR QUÉ UN MODO Y NO EL COMPORTAMIENTO ÚNICO
    Porque el ablation de memoria ya enseñó la lección: la literatura afirmaba
    que la memoria ayuda, se midió, y el resultado fue más fino que la
    afirmación (decisions/0090). Y el propio ablation de TradingAgents no aísla
    el debate —quita el risk management—, así que la mejora está afirmada y no
    medida. Adoptarla por autoridad repetiría el error que ese ablation existió
    para evitar.

    El modo se estampa en la base y entra en `config_sha`, así que una sesión
    con debate es distinguible de una sin él para siempre.

QUÉ ES CADA MODO
    `una_pasada`
        El comportamiento de las 34 sesiones del piloto Claude y las 15 de Team
        Kimi ya corridas. Challenger, Evaluator, gates, Risk Manager, y se
        acabó. Es la condición de referencia y el valor por defecto.

    `arbitrado`
        El Challenger emite además una objeción falsable: qué eje disputa, qué
        sonda lo resuelve y **qué umbral le haría retirarla**. Se corre la
        sonda y ambos roles vuelven a dictaminar viendo el número nuevo, sin
        leerse entre sí. El auto-veto por `STRONG_REJECT` se evalúa sobre el
        veredicto de la ronda 2, así que la objeción tiene que sobrevivir a su
        propia prueba.

    `replica`
        Dos rondas de prosa y ninguna medición: el Evaluator responde al
        `key_argument` y el Challenger contrarreplica. Es literalmente el fallo
        que decisions/0023 anticipó —sin árbitro gana quien escribe mejor— y
        por eso está declarado y sin implementar. Existe para que el brazo
        tenga nombre y no parezca que no se consideró.

POR QUÉ LOS AGENTES NO SE LEEN NI SIQUIERA EN LA RONDA 2
    decisions/0023 declaró la tasa de desacuerdo entre Evaluator y Challenger
    como variable medida por equipo: es evidencia directa sobre la contribución
    #2. Si en la ronda 2 leyeran la narrativa ajena, esa variable dejaría de
    medir dos lecturas independientes. Ven la misma evidencia nueva, nunca la
    opinión del otro.
"""
from __future__ import annotations

from typing import Literal

ModoDebate = Literal["una_pasada", "arbitrado", "replica"]

MODO_POR_DEFECTO: ModoDebate = "una_pasada"

MODOS: tuple[ModoDebate, ...] = ("una_pasada", "arbitrado", "replica")

# `replica` está declarado pero no implementado: dejarlo elegible daría
# corridas que se creen de un brazo y son de otro.
MODOS_EJECUTABLES: tuple[ModoDebate, ...] = ("una_pasada", "arbitrado")


def validar(modo: str) -> ModoDebate:
    if modo not in MODOS:
        raise ValueError(f"modo de debate desconocido: {modo!r}. Usar {MODOS}")
    if modo not in MODOS_EJECUTABLES:
        raise NotImplementedError(
            f"el modo {modo!r} está declarado pero no implementado; "
            f"ejecutables: {MODOS_EJECUTABLES}")
    return modo  # type: ignore[return-value]


def pide_objecion(modo: ModoDebate) -> bool:
    """¿El Challenger tiene que declarar qué le haría retirar su objeción?"""
    return modo == "arbitrado"


def hay_segunda_ronda(modo: ModoDebate) -> bool:
    """¿Se corre la sonda y vuelven a dictaminar los dos roles?"""
    return modo == "arbitrado"
