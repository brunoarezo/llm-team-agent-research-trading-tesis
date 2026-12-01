"""Deflated Sharpe Ratio: corrige el Sharpe por el sesgo de selección.

Fuente: decisions/0018.

EL PROBLEMA
    El Optimizer prueba 100 configuraciones por estrategia y se queda con la
    mejor. Bailey, Borwein, López de Prado y Zhu (Notices of the AMS, 2014)
    formalizan que el Sharpe máximo esperado **bajo la hipótesis nula** —sin
    ningún edge real— crece con el número de ensayos. Un Sharpe de 1,0 salido
    del mejor de 100 intentos no es la misma evidencia que uno de un único
    intento.

    La selección por meseta mitiga el sobreajuste pero no corrige esto: elige
    una zona robusta dentro de la malla, sin decir nada sobre cuánta suerte
    había disponible al explorar 100 puntos. Son controles complementarios.

QUÉ DEVUELVE
    Bailey y López de Prado (Journal of Portfolio Management, 2014) proponen
    el DSR: la probabilidad de que el Sharpe verdadero supere el umbral que
    cabría esperar por azar dado el número de ensayos. Es una probabilidad
    entre 0 y 1, no un ratio: un DSR de 0,95 significa 95% de confianza en que
    el edge no es un artefacto de la búsqueda.

TRES ERRORES DE IMPLEMENTACIÓN QUE ESTE MÓDULO EVITA
    1. **Unidad de frecuencia.** El Sharpe debe entrar sin anualizar, en la
       misma unidad que el número de observaciones. Mezclarlos infla el
       resultado en silencio.
    2. **Convención de curtosis.** La fórmula usa curtosis bruta (la normal
       vale 3), mientras que scipy devuelve por defecto el exceso (la normal
       vale 0). Aquí se pide explícitamente la bruta.
    3. **Tramo.** Los retornos y los ensayos tienen que venir del MISMO tramo:
       aquel en el que ocurrió la selección, es decir el de ajuste. Un Sharpe
       fuera de muestra no arrastra sesgo de selección —esa muestra no
       participó en elegir nada—, así que exigirle el máximo esperado de N
       ensayos lo castiga por un sesgo que no tiene.

       Los tres son la misma familia de fallo: dos magnitudes que parecen
       comparables y vienen de sitios distintos. El primero se cometió
       (decisions/0029) y el tercero también, sobreviviendo doce sesiones como
       el gate que más vetaba (decisions/0052).

PENDIENTE DE VERIFICACIÓN
    Las fórmulas provienen del conocimiento del asistente y no se han
    contrastado con el paper original. Antes de usarlas en la tesis hay que
    verificarlas contra la fuente (decisions/0018).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# Constante de Euler-Mascheroni, que aparece en el máximo esperado de una
# muestra de normales independientes.
EULER_MASCHERONI = 0.5772156649015329

# Barras por año de cada timeframe, con el calendario de 365 días que usa
# VectorBT para anualizar. Sirve para pasar un Sharpe anualizado a por-barra,
# que es la unidad en la que trabaja el DSR.
PERIODS_PER_YEAR = {
    "15min": 365 * 24 * 4,
    "30min": 365 * 24 * 2,
    "1h": 365 * 24,
    "2h": 365 * 12,
    "4h": 365 * 6,
}


def deannualize(sharpe_anualizado: float, timeframe: str) -> float:
    """Pasa un Sharpe anualizado a por-barra.

    Hace falta porque las dos magnitudes que compara el DSR vienen de sitios
    distintos: el Sharpe de la estrategia se calcula aquí a partir de los
    retornos, y por tanto es por-barra, mientras que los Sharpe de la tabla de
    ensayos salen del motor de backtesting ya anualizados.

    Mezclarlos no da un error: da un umbral unas cien veces más alto de lo que
    debería y un DSR de cero para todo. Es el fallo que este módulo advertía en
    su propia cabecera y que se cometió igual (decisions/0029).
    """
    if timeframe not in PERIODS_PER_YEAR:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}. Usar {sorted(PERIODS_PER_YEAR)}.")
    return sharpe_anualizado / math.sqrt(PERIODS_PER_YEAR[timeframe])


@dataclass(frozen=True)
class DeflatedSharpe:
    sharpe: float  # observado, sin anualizar
    deflated: float  # probabilidad de que el Sharpe verdadero supere el umbral
    benchmark_sharpe: float  # umbral esperado por azar dado el nº de ensayos
    n_trials: int
    n_observations: int

    @property
    def survives_selection_bias(self) -> bool:
        """Criterio informativo; el umbral vinculante vive en la configuración."""
        return self.deflated >= 0.95


def probabilistic_sharpe_ratio(
    sharpe: float,
    n_observations: int,
    skew: float,
    kurtosis: float,
    benchmark_sharpe: float = 0.0,
) -> float:
    """Probabilidad de que el Sharpe verdadero supere `benchmark_sharpe`.

    `sharpe` sin anualizar y `kurtosis` bruta (la normal vale 3).
    """
    if n_observations < 2:
        return float("nan")

    # Varianza del estimador del Sharpe, corregida por asimetría y curtosis:
    # los retornos financieros no son normales y asumirlo infla la confianza.
    variance = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if variance <= 0:
        return float("nan")

    z = (sharpe - benchmark_sharpe) * math.sqrt(n_observations - 1) / math.sqrt(variance)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, sharpe_std: float) -> float:
    """Sharpe máximo esperado por azar tras `n_trials` ensayos independientes.

    Es el umbral contra el que hay que medirse: superar cero no basta cuando se
    han probado cien configuraciones.
    """
    if n_trials < 2 or sharpe_std <= 0:
        return 0.0

    g = EULER_MASCHERONI
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(sharpe_std * ((1 - g) * z1 + g * z2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    trial_sharpes: pd.Series | np.ndarray | None = None,
    trial_sharpes_timeframe: str | None = None,
) -> DeflatedSharpe:
    """Calcula el DSR de una estrategia.

    `trial_sharpes` son los Sharpe de todos los ensayos del Optimizer. Su
    dispersión es lo que determina cuánta suerte había disponible: una malla
    con Sharpe muy variables ofrece más margen al azar que una homogénea. Si no
    se pasan, se usa la desviación de los propios retornos como aproximación
    conservadora.

    `trial_sharpes_timeframe` indica que esos Sharpe vienen **anualizados** y
    hay que pasarlos a por-barra. Omitirlo cuando lo están infla el umbral unas
    cien veces y produce un DSR de cero para cualquier estrategia.
    """
    r = returns.dropna()
    n = len(r)
    if n < 3:
        raise ValueError(f"Se necesitan al menos 3 observaciones, hay {n}.")

    std = float(r.std())
    # Comparar contra cero exacto es frágil: la varianza de una serie constante
    # sale del orden de 1e-19 por precisión de punto flotante, no 0.0.
    if not math.isfinite(std) or std < 1e-12:
        raise ValueError("Retornos constantes: el Sharpe no está definido.")

    sharpe = float(r.mean() / std)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # bruta: la normal vale 3

    # Los ensayos penalizados llegan como -inf y np.std sobre un array con
    # infinitos devuelve NaN, que se propagaría hasta el DSR sin avisar.
    finitos = None
    if trial_sharpes is not None:
        valores = np.asarray(trial_sharpes, dtype=float)
        if trial_sharpes_timeframe is not None:
            factor = math.sqrt(PERIODS_PER_YEAR[trial_sharpes_timeframe])
            valores = valores / factor
        finitos = valores[np.isfinite(valores)]

    if finitos is not None and len(finitos) > 1:
        sharpe_std = float(np.std(finitos, ddof=1))
    else:
        sharpe_std = 1.0 / math.sqrt(n)  # dispersión bajo la nula

    benchmark = expected_max_sharpe(n_trials, sharpe_std)
    deflated = probabilistic_sharpe_ratio(sharpe, n, skew, kurt, benchmark)

    return DeflatedSharpe(
        sharpe=sharpe,
        deflated=deflated,
        benchmark_sharpe=benchmark,
        n_trials=n_trials,
        n_observations=n,
    )


def min_backtest_length(n_trials: int, target_sharpe: float = 1.0) -> float:
    """Años de historia necesarios para que probar `n_trials` no garantice basura.

    Teorema 2 de Bailey, Borwein, López de Prado y Zhu (Notices of the AMS,
    2014), verificado contra los dos casos de calibración del propio paper:
    con 5 años no deberían probarse más de 45 configuraciones independientes, y
    con 2 años no más de 7.

    `MinBTL ≈ (E[max_N])² / SR*²`, donde SR* es el Sharpe anualizado que se
    pretende afirmar.

    ES CONDICIÓN NECESARIA, NO SUFICIENTE: un backtest puede estar sobreajustado
    aunque se calcule sobre una muestra mayor que MinBTL.
    """
    if target_sharpe <= 0:
        raise ValueError(f"El Sharpe objetivo debe ser positivo, es {target_sharpe}.")
    return (expected_max_sharpe(n_trials, 1.0) / target_sharpe) ** 2


def max_trials_for_history(years: float, target_sharpe: float = 1.0) -> int:
    """Ensayos que tolera una historia dada. Es el inverso de `min_backtest_length`.

    Se resuelve por búsqueda porque `expected_max_sharpe` no tiene inversa
    cerrada. Devuelve el mayor N cuyo MinBTL cabe en `years`.
    """
    if years <= 0:
        raise ValueError(f"Los años deben ser positivos, son {years}.")
    n = 1
    while min_backtest_length(n + 1, target_sharpe) <= years:
        n += 1
        if n > 100_000:  # cota de seguridad
            break
    return n
