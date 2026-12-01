"""Asignador de Thompson sampling: decide en qué celda se gasta cada envío (decisions/0185).

QUÉ MIDE
    La descomposición de H1 mostró que la mayor parte de la ventaja de la mesa viene
    de cómo su líder reparte el presupuesto entre celdas (familia x timeframe x
    instrumento). Este módulo toma esa decisión sin un LLM, con la misma información
    que el líder ve en la memoria v2: los recuentos de envíos y aprobadas por celda.
    Si el pipeline lineal con este asignador cierra la brecha, lo que vale del líder
    es una decisión que un algoritmo simple puede tomar (H3).

LA PREVIA JERÁRQUICA
    Con una Beta(1, 1) por celda, entre ~1.400 celdas casi vacías el máximo de los
    sorteos sale casi siempre de una celda sin datos: el asignador exploraría al azar.
    Cada celda arranca entonces con la tasa de su familia en ese timeframe, m, y una
    fuerza de `ALFA0` envíos: Beta(ALFA0·m, ALFA0·(1−m)). Lo observado en la celda se
    suma encima. `ALFA0` es el único parámetro y se fija en el pre-registro.

QUÉ NO HACE
    No se adapta dentro de la sesión: las celdas se sortean una vez, al principio,
    porque el investigador propone todas las ideas antes de que ninguna pase por el
    laboratorio. El líder de la mesa sí puede adaptarse; eso juega en contra del
    asignador y se declara.

Funciones puras, sin LLM ni base de datos: reciben un `MapaTerreno`.
"""
from __future__ import annotations

import hashlib
from typing import NamedTuple

import numpy as np

from team_agent.agents.terreno import (
    FAMILIAS, MapaTerreno, celda_de, familia_de_tipo, instrumento_agregado, marginal)
from team_agent.config.mercado_disponible import TIMEFRAMES, instrumentos_validos

# Cuántos envíos "vale" la previa de una celda (decisions/0185). Fijado en PREREG-H3.
ALFA0 = 10.0


class Asignada(NamedTuple):
    familia: str
    timeframe: str
    instrumento: str   # símbolo suelto, o "par:clase/clase" como en el mapa


# Con qué empieza el `type` de una idea de cada familia. Son prefijos que
# `terreno.familia_de_tipo` reconoce, así que la idea cae en la celda pedida.
_TIPO_SUGERIDO = {
    "tendencia": "trend", "reversion": "mean_reversion", "ruptura": "breakout",
    "volatilidad": "volatility", "primas": "carry", "intradia": "intraday",
    "calendario": "calendar", "pares": "pairs", "liquidez": "liquidity",
}

_CLASE_LARGA = {"fx": "divisas", "idx": "índices", "met": "metales", "ene": "energía",
                "acc": "acciones de EE. UU.", "cri": "criptomonedas", "otro": "otra clase"}


def tipo_sugerido(familia: str) -> str:
    return _TIPO_SUGERIDO[familia]


def candidatas(mapa: MapaTerreno) -> list[Asignada]:
    """Todas las celdas que se pueden pedir, en orden fijo.

    Las familias con nombre (no `otros`, que es lo que no se pudo clasificar) por
    los cinco timeframes y los instrumentos del universo. `pares` no va sobre un
    instrumento suelto; los pares entran como las celdas `par:` que ya existen en el
    mapa, porque hay cientos de combinaciones de patas y solo las del mapa tienen
    una clase reconocible.
    """
    sueltas = {Asignada(f, tf, i)
               for f in FAMILIAS if f not in ("otros", "pares")
               for tf in TIMEFRAMES for i in instrumentos_validos()}
    de_pares = {Asignada(c.familia, c.timeframe, c.instrumento)
                for c in mapa.celdas
                if c.instrumento.startswith("par:") and c.familia != "otros"}
    return sorted(sueltas | de_pares)


def tasa_global(mapa: MapaTerreno) -> float:
    a = sum(c.aprobadas for c in mapa.celdas)
    n = sum(c.envios for c in mapa.celdas)
    return (a + 1) / (n + 2)


def tasa_de_familia(mapa: MapaTerreno, familia: str, timeframe: str,
                    alfa0: float = ALFA0) -> float:
    """m: la tasa de la familia en ese timeframe, contraída hacia la global con la misma
    fuerza `alfa0` (decisions/0187). Sin contraer, una familia con 3 envíos y 0 aprobadas
    salía con 20% por el suavizado de Laplace y se llevaba los sorteos."""
    g = tasa_global(mapa)
    marg = marginal(mapa, familia, timeframe)
    if marg is None:
        return g
    return (marg.aprobadas + alfa0 * g) / (marg.envios + alfa0)


def posterior(celda, mapa: MapaTerreno, alfa0: float = ALFA0) -> tuple[float, float]:
    """(a, b) de la Beta de una celda. Tres niveles: la tasa global, la de su familia en
    ese timeframe (contraída hacia la global) y lo observado en la celda."""
    f, tf, inst = celda
    m = tasa_de_familia(mapa, f, tf, alfa0)
    propia = celda_de(mapa, f, tf, inst)
    a_obs = propia.aprobadas if propia else 0
    r_obs = (propia.envios - propia.aprobadas) if propia else 0
    return alfa0 * m + a_obs, alfa0 * (1 - m) + r_obs


def _semilla(texto: str) -> int:
    return int.from_bytes(hashlib.sha256(texto.encode("utf-8")).digest()[:8], "big")


def sortear(mapa: MapaTerreno, n: int, semilla: str, alfa0: float = ALFA0) -> list[Asignada]:
    """n sorteos de Thompson independientes, con reemplazo: una celda puede salir varias
    veces, como el líder puede mandar varias ideas al mismo lugar. La semilla es texto
    (`equipo:sesión`) para que cada sesión sea reproducible."""
    cs = candidatas(mapa)
    ab = np.array([posterior(c, mapa, alfa0) for c in cs])
    rng = np.random.default_rng(_semilla(semilla))
    muestras = rng.beta(ab[:, 0], ab[:, 1], size=(n, len(cs)))
    return [cs[i] for i in muestras.argmax(axis=1)]


def describir_celda(celda) -> str:
    """La celda en palabras, para el prompt. Sin números salvo el timeframe: la regla
    de `terreno` (solo enteros) vale también acá."""
    f, tf, inst = celda
    if inst.startswith("par:"):
        a, _, b = inst[4:].partition("/")
        donde = (f"un par cuyas dos patas son de {_CLASE_LARGA.get(a, a)} y "
                 f"{_CLASE_LARGA.get(b, b)} (dos instrumentos en `instruments`)")
    else:
        donde = f"{inst} (un solo instrumento en `instruments`)"
    return (f"familia {f} (`type` que empiece con \"{tipo_sugerido(f)}\"), "
            f"sobre {donde}, en el marco {tf}")


def simbolo_de(idea) -> str:
    """El símbolo con el que la idea entra al mapa: el primero, o `a-b` si es un par."""
    inst = [s.lower() for s in idea.instruments]
    return "-".join(inst[:2]) if len(inst) >= 2 else (inst[0] if inst else "")


def cumple(idea, celda) -> bool:
    """Si la idea cae en la celda que se le pidió, con las mismas reglas que el mapa."""
    f, tf, inst = celda
    return (familia_de_tipo(idea.type) == f and idea.timeframe == tf
            and instrumento_agregado(simbolo_de(idea)) == inst)
