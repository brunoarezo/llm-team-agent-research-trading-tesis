"""Comprobación de que cada parámetro declarado hace algo.

POR QUÉ EXISTE
    En el piloto 6, `vol_window` daba Sharpe +0,26 y exactamente 800
    operaciones para todo valor entre 2 y 100. Alimentaba el escalado por
    volatilidad de la posición, y `generate_signals` devuelve solo señales
    booleanas: **el dimensionamiento se descartaba entero** (decisions/0033).

    El modelo no se equivocó — escribió un TSMOM con vol-targeting, que es como
    se escribe. Nuestro contrato es más estrecho de lo que la instrucción deja
    escribir, y no avisaba.

QUÉ ROMPE UN PARÁMETRO MUERTO
    No es ruido cosmético. Un eje inerte:

    - gasta uno de los cinco permitidos, que existen como regularización
      anti-overfitting (decisions/0019);
    - puede disparar el veto de óptimo en el borde y matar una estrategia buena;
    - **infla la robustez medida**: mover un eje que no hace nada da siempre
      "el vecino aguanta", así que ensancha la meseta y hace pasar la sonda de
      vecindario.

    El tercero es el peor: hace que una estrategia parezca más robusta de lo
    que es, que es justo lo contrario de lo que los gates buscan.

VARIOS PUNTOS BASE, NO SOLO EL CENTRO
    Un parámetro puede estar muerto en un punto del espacio y vivo en otro — por
    ejemplo si alimenta un filtro que está inactivo con el valor central de otro
    parámetro. Sondear solo el centro produciría falsos positivos, y un falso
    positivo aquí mata una estrategia correcta.

    Se declara muerto solo el que no cambia **ninguna** señal en **ninguno** de
    los puntos base probados. Es deliberadamente conservador: ante la duda, vivo.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Fracciones del rango donde se sitúan los demás parámetros al sondear uno.
# Tres puntos separados bastan para que un filtro inactivo en el centro tenga
# ocasión de activarse, sin multiplicar el coste.
PUNTOS_BASE = (0.25, 0.5, 0.75)

# Dónde se prueba el parámetro bajo examen dentro de su propio rango.
SONDAS = (0.0, 1.0)


@dataclass(frozen=True)
class LivenessResult:
    dead: list[str]
    checked: list[str]

    @property
    def ok(self) -> bool:
        return not self.dead

    @property
    def problem(self) -> str | None:
        if self.ok:
            return None
        cuales = ", ".join(sorted(self.dead))
        return (
            f"parámetros declarados que no cambian ninguna señal: {cuales}. "
            "Cada parámetro de PARAM_SPACE debe influir en las entradas o las "
            "salidas. Si solo afecta al tamaño de la posición, elimínalo: el "
            "contrato devuelve señales booleanas y el dimensionamiento no forma "
            "parte de la salida."
        )


def _valor(low: float, high: float, kind: str, fraccion: float):
    bruto = low + (high - low) * fraccion
    return int(round(bruto)) if kind == "int" else float(bruto)


def check_liveness(
    signal_fn, param_space: dict, *marcos: pd.DataFrame
) -> LivenessResult:
    """Devuelve qué parámetros no alteran las señales en ningún punto probado.

    `signal_fn(*marcos, **params)` devuelve la tupla de señales: dos series con
    un instrumento, cuatro con un par. Se comparan todas, así que un parámetro
    que solo mueve la pata corta cuenta como vivo (decisions/0043).

    Un parámetro cuya evaluación lanza excepción se considera **vivo**: que
    rompa en un extremo no es lo mismo que ser inerte, y ese fallo lo cazan el
    smoke test y el optimizador.
    """
    dead: list[str] = []

    for objetivo in param_space:
        cambia = False
        for fraccion_base in PUNTOS_BASE:
            base = {
                nombre: _valor(low, high, kind, fraccion_base)
                for nombre, (low, high, kind) in param_space.items()
            }
            try:
                referencia = signal_fn(*marcos, **base)
            except Exception:  # noqa: BLE001 — un fallo aquí no es inercia
                cambia = True
                break

            low, high, kind = param_space[objetivo]
            for fraccion in SONDAS:
                prueba = dict(base)
                prueba[objetivo] = _valor(low, high, kind, fraccion)
                if prueba[objetivo] == base[objetivo]:
                    continue
                try:
                    salida = signal_fn(*marcos, **prueba)
                except Exception:  # noqa: BLE001
                    cambia = True
                    break
                if not all(_igual(a, b) for a, b in zip(salida, referencia)):
                    cambia = True
                    break
            if cambia:
                break

        if not cambia:
            dead.append(objetivo)

    return LivenessResult(dead=dead, checked=list(param_space))


def _igual(a, b) -> bool:
    try:
        return bool(a.equals(b))
    except AttributeError:
        return bool(a == b)
