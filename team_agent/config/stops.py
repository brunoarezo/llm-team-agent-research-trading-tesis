"""Modos de stop loss: el tercer eje declarado del experimento.

QUÉ RESUELVE
    Una de cada cuatro estrategias aprobadas tiene al menos una operación que
    pierde 5% o más del capital, y el 73% no declara ningún parámetro de stop.
    Nada en el sistema lo pide: el prompt del Coder no menciona la palabra y
    ninguno de los seis gates mide cola ni drawdown.

POR QUÉ UN MODO Y NO EL COMPORTAMIENTO ÚNICO
    Cambiar el contrato para todas las sesiones partiría la serie en dos
    condiciones sin un control con el que medir la diferencia. El modo se
    estampa en `config_sha`, así que una sesión con stop es distinguible de una
    sin él para siempre, igual que el modo de memoria y el de debate.

QUÉ ES CADA MODO
    `sin_stop`
        El comportamiento de las 109 sesiones con datos corridas hasta hoy.
        Ninguna estrategia declara distancia de stop y el motor no aplica
        ninguno. Es la condición de referencia.

    `declarado`
        El brazo nuevo. La estrategia declara `STOP_SPACE` con un `stop_atr`
        cuyo máximo no puede pasar `STOP_ATR_MAX`, y el motor lo aplica con
        detección intrabarra. El modelo decide CUÁNTO; el motor decide CÓMO.

    `uniforme`
        El motor aplicaría el mismo stop a todas las estrategias, sin que el
        modelo elija nada. Aislaría el efecto de acotar la cola sin mezclarlo
        con la habilidad del equipo para elegir el stop, que es una pregunta
        distinta y legítima. Sin implementar todavía; el modo existe para que
        el brazo esté nombrado y no parezca que no se consideró.

    `declarado_opcional`
        El brazo `declarado` aprueba a 0,76% contra 3,9% del control, y el
        diagnóstico medido (decisions/0119) dice que el embudo se corre en el
        OPTIMIZER, no en los gates: el 36,5% de sus caídas son "ninguna
        configuración resultó rentable" contra 22,3% en `sin_stop`. Un stop de
        ≤`STOP_ATR_MAX` múltiplos de ATR es incompatible con la lógica de
        muchas estrategias -- una reversión a la media necesita poder aguantar
        que el precio siga un tramo en contra antes de revertir -- así que
        exigirlo de entrada no filtra estrategias malas: impide *encontrar* la
        ventaja que sí tienen.

        La estrategia sigue declarando `STOP_SPACE` exactamente igual que en
        `declarado` -- el rango es cosa del Coder --, pero el optimizador gana
        un eje binario (`usa_stop`) que puede resolver que, para ESTA
        estrategia, el stop no vale la pena. Eximirse no es aflojar el listón:
        es instrumentar la pregunta "¿cuántas estrategias con edge real no
        admiten un stop de este tipo?", que con el modo `declarado` puro no se
        puede distinguir de "no encontró edge".
"""
from __future__ import annotations

from typing import Literal

ModoStop = Literal["sin_stop", "declarado", "uniforme", "declarado_opcional"]

MODO_POR_DEFECTO: ModoStop = "sin_stop"

MODOS: tuple[ModoStop, ...] = ("sin_stop", "declarado", "uniforme", "declarado_opcional")

# Los que ya se pueden correr. `uniforme` está declarado pero no implementado:
# dejarlo elegible daría corridas que se creen de un brazo y son de otro.
MODOS_EJECUTABLES: tuple[ModoStop, ...] = ("sin_stop", "declarado", "declarado_opcional")


def validar(modo: str) -> ModoStop:
    if modo not in MODOS:
        raise ValueError(f"modo de stop desconocido: {modo!r}. Usar {MODOS}")
    if modo not in MODOS_EJECUTABLES:
        raise NotImplementedError(
            f"el modo {modo!r} está declarado pero no implementado; "
            f"ejecutables: {MODOS_EJECUTABLES}")
    return modo  # type: ignore[return-value]


def pide_stop(modo: ModoStop) -> bool:
    """¿El contrato exige que la estrategia declare su distancia de stop?

    `declarado_opcional` también la exige: quien elige USARLA o no es el
    optimizador, pero el rango (`STOP_SPACE`) lo sigue declarando el Coder,
    igual que en `declarado`.
    """
    return modo in ("declarado", "declarado_opcional")


def stop_opcional(modo: ModoStop) -> bool:
    """¿Puede el optimizador elegir NO usar el stop declarado?

    Solo `declarado_opcional`: en `declarado` el stop es obligatorio una vez
    declarado el espacio, y en `sin_stop`/`uniforme` la pregunta no aplica.
    """
    return modo == "declarado_opcional"
