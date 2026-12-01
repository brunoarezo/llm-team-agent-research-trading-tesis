"""Detector de lookahead: ¿la señal usa datos que aún no existían?

Adaptado de `lib/lookahead_detector.py` del repo preview, que lo aplicó sobre
774 estrategias. Se importa el **algoritmo**, no ningún hallazgo suyo
(decisions/0004).

CÓMO FUNCIONA
    Un indicador que mira hacia atrás da exactamente el mismo valor en la barra
    `i` exista o no dato posterior a `i`. Uno que mira al futuro, no. Entonces:
    se calcula la señal sobre el frame completo y sobre el frame truncado en
    `i`, y se compara el valor en `i`. Si difieren, la señal usó el futuro.

    Es una prueba directa, no una heurística sobre el código fuente: caza tanto
    los mecanismos conocidos (`shift(-n)`, `rolling(center=True)`, `bfill`,
    `interpolate`) como cualquier otro que no se nos haya ocurrido enumerar.

DÓNDE SE APLICA
    Gate 1 de decisions/0006, y corre **antes** del Optimizer: mata barato y
    evita gastar cien iteraciones de optimización sobre código muerto.

COSTE
    Comparar todas las posiciones sería cuadrático. Se sondea un subconjunto
    equiespaciado, que es determinista (sin semilla) y suficiente: un lookahead
    real afecta a toda la serie, no a una barra suelta.

LIMITACIÓN, Y POR QUÉ CONDICIONA EL CONTRATO DEL CODER
    Un umbral booleano puede ocultar la fuga. Si la señal es
    `close / close.max() > 0.9`, el denominador usa el futuro, pero la
    diferencia solo se ve cuando llega a voltear el booleano; en el resto de
    las barras ambas versiones dan el mismo `True`/`False`.

    Por eso el Coder debe devolver también los **indicadores intermedios**, no
    únicamente la señal final: sobre valores continuos la discrepancia aparece
    siempre. `detect_lookahead` acepta un DataFrame precisamente para eso.

EL VEREDICTO ES RELATIVO A LA SERIE CON LA QUE SE PROBÓ
    Lo que se detecta es la fuga **efectiva**: que el dato futuro cambie el
    valor. Una fórmula como `close / close.max()` mira el futuro siempre, pero
    si el máximo global ya ocurrió antes de la barra sondeada, ambas versiones
    coinciden y no hay nada que reportar — en esa serie, y solo en esa, no hay
    diferencia observable.

    Consecuencia práctica: conviene sondear sobre tramos con tendencia, donde
    aparecen extremos nuevos, porque discriminan mucho mejor que un tramo
    lateral. "Limpia" significa limpia sobre los datos probados.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

SignalFn = Callable[..., pd.Series | pd.DataFrame]

# Sondas por defecto. Con 64 posiciones repartidas, un lookahead sistemático
# aparece en prácticamente todas.
DEFAULT_N_PROBES = 64

# Margen inicial que se salta, para no sondear el calentamiento de los
# indicadores, donde los NaN son legítimos.
DEFAULT_WARMUP_FRACTION = 0.25

# Por debajo de esto no hay serie suficiente para que el sondeo signifique algo:
# los indicadores no llegan a calentar y las sondas caen casi todas juntas.
MIN_BARS = 50


@dataclass(frozen=True)
class LookaheadHit:
    position: int
    column: str
    value_full: object
    value_truncated: object


def _as_frame(out: pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(out, pd.Series):
        return out.to_frame(name=out.name or "signal")
    return out


def _equal(a, b) -> bool:
    """Dos NaN se consideran iguales; los flotantes se comparan con tolerancia."""
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return bool(np.isclose(a, b, rtol=1e-9, atol=1e-12))
    return bool(a == b)


def detect_lookahead(
    signal_fn: SignalFn,
    *marcos: pd.DataFrame,
    n_probes: int = DEFAULT_N_PROBES,
    warmup_fraction: float = DEFAULT_WARMUP_FRACTION,
    **params,
) -> list[LookaheadHit]:
    """Devuelve las discrepancias encontradas. Lista vacía = señal limpia.

    `signal_fn` recibe uno o varios DataFrame OHLCV y los parámetros de la
    estrategia, y devuelve una Serie o un DataFrame alineado con ellos.

    **Los marcos se truncan todos en la misma posición.** Truncar solo uno
    dejaría al otro entero, y una fuga que cruzara de un instrumento al otro
    pasaría inadvertida — que es justo el riesgo nuevo de una estrategia de par
    (decisions/0043).
    """
    if not marcos:
        raise ValueError("Hace falta al menos un DataFrame OHLCV.")
    ohlcv = marcos[0]
    if any(len(m) != len(ohlcv) for m in marcos):
        raise ValueError(
            "Los marcos deben venir alineados: "
            f"{[len(m) for m in marcos]} barras."
        )
    n = len(ohlcv)
    if n < MIN_BARS:
        raise ValueError(
            f"Serie demasiado corta para sondear: {n} barras, se necesitan al menos {MIN_BARS}."
        )
    start = int(n * warmup_fraction)

    full = _as_frame(signal_fn(*marcos, **params))
    if len(full) != n:
        raise ValueError(
            f"La señal devolvió {len(full)} filas para {n} barras: debe estar alineada con el OHLCV."
        )

    positions = np.unique(np.linspace(start, n - 1, num=min(n_probes, n - start), dtype=int))

    hits: list[LookaheadHit] = []
    for pos in positions:
        truncated = _as_frame(signal_fn(*(m.iloc[: pos + 1] for m in marcos), **params))
        for col in full.columns:
            a = full[col].iloc[pos]
            b = truncated[col].iloc[-1]
            if not _equal(a, b):
                hits.append(LookaheadHit(int(pos), str(col), a, b))
    return hits


def has_lookahead(signal_fn: SignalFn, *marcos: pd.DataFrame, **params) -> bool:
    return bool(detect_lookahead(signal_fn, *marcos, **params))
