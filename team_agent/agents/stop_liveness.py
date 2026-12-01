"""El stop declarado tuvo que actuar al menos una vez.

POR QUÉ NO ALCANZA `param_liveness`
    Esa comprobación (decisions/0033) mueve un parámetro y mira si cambia
    alguna SEÑAL. El stop no cambia ninguna: lo aplica el motor sobre las
    señales ya calculadas. Un `stop_atr` inerte pasaría esa prueba sin que
    nadie lo note.

QUÉ ROMPE UN STOP QUE NO SE DISPARA
    Exactamente lo que el brazo existe para evitar. Una estrategia con un stop
    declarado pero nunca alcanzado tiene la misma cola que una sin stop, y
    entraría al análisis contada como "con stop", diluyendo el efecto que se
    quiere medir.

    Es el mismo fallo que el tope de STOP_ATR_MAX previene por arriba; esto lo
    previene por evidencia (decisions/0117).
"""
from __future__ import annotations


def revisar_stop(result, stop_atr: float) -> str | None:
    """Devuelve el problema, o `None` si el stop está vivo.

    Sin operaciones no se juzga: una estrategia que no opera la vetan los pisos
    de evidencia, y afirmar aquí que su stop está muerto sería describir mal
    por qué cayó.
    """
    if result.n_trades == 0:
        return None
    if result.n_stops == 0:
        return (f"el stop declarado ({stop_atr:.2f}xATR) no se disparó en ninguna "
                f"de las {result.n_trades} operaciones: está fuera de alcance y "
                f"la estrategia no tiene protección real")
    return None
