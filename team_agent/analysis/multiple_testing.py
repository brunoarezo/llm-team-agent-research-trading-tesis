"""Corrección por testeo múltiple a nivel de equipo: BHY y descuento de Sharpe.

QUÉ CORRIGE, Y POR QUÉ NO BASTA EL DSR
    El Deflated Sharpe corrige haber probado 25 **configuraciones de una
    estrategia**. Nada corregía haber probado **cientos de estrategias**. Son
    dos niveles del mismo problema y hacían falta los dos (decisions/0019).

    El dato que lo vuelve urgente: sobre 225 estrategias evaluadas, el reparto
    de los p del monkey test es indistinguible de una uniforme
    (Kolmogorov-Smirnov D = 0,057, p = 0,45). Bajo la hipótesis de que ninguna
    tiene ventaja, esos p se reparten uniformemente — y se reparten
    uniformemente. Hay un exceso leve en la cola baja (19 con p < 0,05 frente a
    11 esperadas) compatible con que un puñado sí tenga algo real, pero como
    población no se distingue del azar.

    Sin esta corrección, **probar más ideas no encuentra más ventaja: encuentra
    más suerte**, y el número de aprobadas mejora mientras su significado
    empeora.

POR QUÉ ES ANÁLISIS Y NO UN GATE
    decisions/0019 ya lo decidió y la implementación lo respeta: aplicarlo como
    veto durante las sesiones haría que la aprobación de una estrategia
    dependiera de cuántas se probaran **después** de ella, y cambiaría la tasa
    de aprobación por equipo, que es justo la variable dependiente que la tesis
    mide.

    Aquí se responde otra pregunta: *de las que aprobamos, ¿cuántas sobreviven
    a corregir por haberlas buscado entre cientos?*

POR QUÉ BHY Y NO BONFERRONI
    Harvey y Liu (*Evaluating Trading Strategies*, JPM 2015) lo recomiendan
    explícitamente: Bonferroni y Holm controlan la probabilidad de **algún**
    falso positivo, que con cientos de pruebas es tan estricto que no sobrevive
    nada. BHY controla la **proporción esperada de falsos** entre las
    rechazadas, que es la pregunta que de verdad importa cuando se buscan
    varias estrategias a la vez.

    La variante de Yekutieli (2001) añade el factor c(M) = Σ 1/i, que la hace
    válida **bajo dependencia arbitraria** entre las pruebas. Hace falta: dos
    estrategias sobre el mismo instrumento y timeframe no son independientes.

DE DÓNDE SALE EL p DE CADA ESTRATEGIA
    Del Sharpe **fuera de muestra**, vía el Ratio de Sharpe Probabilístico:
    `PSR` da P(Sharpe verdadero > 0) corrigiendo por asimetría y curtosis, así
    que `1 - PSR` es el p-valor de una prueba unilateral.

    No se usa el p del monkey test aunque sea el candidato natural: se calcula
    sobre 200 estrategias aleatorias, así que su resolución mínima es 0,005.
    Con M = 225 y c(M) ≈ 6, BHY exige p ≤ 7·10⁻⁵ para la primera rechazada, y
    **ningún monkey test puede bajar de 0,005 por construcción**. Usarlo daría
    cero supervivientes siempre, por un límite del instrumento y no por la
    evidencia.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from team_agent.backtesting.deflated_sharpe import probabilistic_sharpe_ratio


@dataclass(frozen=True)
class Superviviente:
    """Una estrategia contrastada contra todas las que el equipo probó."""

    id: str
    p_valor: float
    p_ajustado: float
    sobrevive: bool
    sharpe: float
    sharpe_descontado: float

    @property
    def descuento(self) -> float:
        """Fracción del Sharpe que se lleva la corrección."""
        if not self.sharpe:
            return 0.0
        return 1 - self.sharpe_descontado / self.sharpe


def p_valor_de(returns: pd.Series) -> float:
    """p-valor unilateral de que el Sharpe verdadero sea mayor que cero.

    Vía PSR, que corrige por asimetría y curtosis: los retornos financieros no
    son normales y asumirlo infla la confianza.
    """
    r = returns.dropna()
    sd = float(r.std())
    if len(r) < 3 or not math.isfinite(sd) or sd < 1e-12:
        return float("nan")
    psr = probabilistic_sharpe_ratio(
        float(r.mean() / sd), len(r), float(stats.skew(r)),
        float(stats.kurtosis(r, fisher=False)), 0.0)
    return float(np.clip(1.0 - psr, 0.0, 1.0))


def constante_yekutieli(m: int) -> float:
    """c(M) = Σ 1/i, el factor que hace BHY válido bajo dependencia arbitraria."""
    return float(sum(1.0 / i for i in range(1, m + 1))) if m > 0 else 1.0


def bhy(p_valores: list[float], q: float = 0.10) -> tuple[list[bool], list[float]]:
    """Benjamini-Hochberg-Yekutieli: controla la proporción esperada de falsos.

    Devuelve, en el orden de entrada, qué hipótesis se rechazan y el p ajustado
    de cada una. Los NaN no se rechazan nunca y su p ajustado es NaN.
    """
    finitos = [(i, p) for i, p in enumerate(p_valores) if not math.isnan(p)]
    n = len(p_valores)
    rechaza = [False] * n
    ajustado = [float("nan")] * n
    if not finitos:
        return rechaza, ajustado

    m = len(finitos)
    c = constante_yekutieli(m)
    orden = sorted(finitos, key=lambda par: par[1])

    # Umbral de paso: el mayor k con p(k) <= k·q / (M·c(M)).
    k_max = 0
    for k, (_, p) in enumerate(orden, start=1):
        if p <= k * q / (m * c):
            k_max = k
    for idx, _ in orden[:k_max]:
        rechaza[idx] = True

    # p ajustado, monótono de mayor a menor para que no baje al subir el rango.
    minimo = 1.0
    for k in range(m, 0, -1):
        idx, p = orden[k - 1]
        minimo = min(minimo, min(1.0, m * c * p / k))
        ajustado[idx] = minimo
    return rechaza, ajustado


def sharpe_descontado(sharpe: float, p_ajustado: float, n_observaciones: int) -> float:
    """El Sharpe que justifica el p ya corregido por testeo múltiple.

    Procedimiento de Harvey y Liu: se lleva el p ajustado a un estadístico t y
    se pregunta qué Sharpe lo habría producido. La diferencia con el original
    es lo que el testeo múltiple se lleva.
    """
    if n_observaciones < 2 or math.isnan(p_ajustado):
        return float("nan")
    if p_ajustado >= 1.0:
        return 0.0
    t = float(stats.norm.ppf(1.0 - p_ajustado))
    return max(0.0, t / math.sqrt(n_observaciones)) * (1 if sharpe >= 0 else -1)


def contrastar_equipo(
    estrategias: dict[str, pd.Series], q: float = 0.10
) -> list[Superviviente]:
    """Corrige TODAS las estrategias que el equipo probó, no solo las aprobadas.

    Meter únicamente las aprobadas sería el error que la corrección existe para
    impedir: el denominador es cuántas hipótesis se pusieron a prueba, y las
    que se descartaron también se pusieron a prueba.
    """
    ids = list(estrategias)
    series = [estrategias[i] for i in ids]
    p = [p_valor_de(s) for s in series]
    rechaza, ajustado = bhy(p, q)

    salida = []
    for i, sid in enumerate(ids):
        r = series[i].dropna()
        sd = float(r.std())
        sh = float(r.mean() / sd) if len(r) > 2 and sd > 1e-12 else float("nan")
        salida.append(Superviviente(
            id=sid, p_valor=p[i], p_ajustado=ajustado[i], sobrevive=rechaza[i],
            sharpe=sh, sharpe_descontado=sharpe_descontado(sh, ajustado[i], len(r))))
    return salida
