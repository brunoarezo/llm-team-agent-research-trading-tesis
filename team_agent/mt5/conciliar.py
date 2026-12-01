"""Emparejamiento de las operaciones de Python contra las de MT5.

Fuente: decisions/0059 (verificación en MT5 en dos etapas).

QUÉ SE COMPARA, Y POR QUÉ NO SON LAS MÉTRICAS
    Dos operaciones son la misma si coinciden en la **barra que generó la
    señal** y en la dirección. El criterio es binario y diagnostica solo: si una
    barra difiere, se ve exactamente cuál.

    Comparar métricas agregadas con una tolerancia parecía más flexible y es
    peor: un EA puede acertar el agregado compensando errores —entrar tarde en
    unas y temprano en otras— y quedaría declarado fiel sin serlo.

LA TRAMPA QUE ESTE MÓDULO EXISTE PARA EVITAR
    Los dos lados estampan cosas distintas en el timestamp de la operación:

      · Python  → la barra que GENERÓ la señal (backtesting/engine.py lo
                  advierte: el precio de llenado ya es el de la siguiente).
      · MT5     → la barra en la que se EJECUTÓ.

    Compararlos en crudo produce un desfase de una barra en el 100% de las
    operaciones, que se lee como un fallo del port y no lo es. Por eso las
    operaciones de MT5 se construyen con `Operacion.desde_ejecucion`, que
    retrocede al índice de la barra anterior.

    Retrocede **por posición en el índice, no restando tiempo**: el remuestreo
    descarta los periodos vacíos, así que entre el viernes y el lunes hay una
    barra de distancia y 52 horas de reloj.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

# La puerta de decisions/0059. El objetivo real es 1,0; este margen cubre el
# redondeo en coma flotante justo sobre un umbral, no es un colchón: toda
# operación no emparejada se explica en la bitácora.
UMBRAL_EMPAREJADAS = 0.99
UMBRAL_SALIDA = 0.99
UMBRAL_HUERFANAS_MT5 = 0.01


class Diagnostico(Enum):
    """Patrón de divergencia. Cada uno apunta a una causa concreta."""

    # Todas desplazadas el mismo número de barras: índice de barra en MQL5
    # (`[0]` es la que se está formando, no la última cerrada).
    DESFASE_CONSTANTE = "desfase constante de barras"
    # Faltan las primeras y el resto coincide: el warm-up del port no coincide
    # con el `min_periods` de pandas.
    WARM_UP = "warm-up distinto"
    # Coincide hasta una fecha y después nada: hueco en la siembra o límites de
    # barra desalineados.
    CORTE_AL_FINAL = "corte a partir de una fecha"
    # Entradas bien, salidas mal: la máquina de estados de la salida (trailing,
    # max_hold) está mal portada.
    SALIDA = "las salidas no coinciden"
    # Divergencias sueltas en el medio: casi siempre redondeo sobre el umbral, o
    # un indicador nativo de MQL5 colado en el port.
    AISLADA = "divergencias aisladas"


@dataclass(frozen=True)
class Operacion:
    """Una operación, con los dos timestamps separados a propósito.

    `barra_senal_*` es contra lo que se empareja; `barra_ejecucion_*` es lo que
    determina el precio. Mantener los dos evita tener que recordar cuál guarda
    cada motor.
    """

    n: int
    direccion: str  # "largo" | "corto"
    barra_senal_entrada: pd.Timestamp
    barra_ejecucion_entrada: pd.Timestamp
    precio_entrada: float
    barra_senal_salida: pd.Timestamp | None
    barra_ejecucion_salida: pd.Timestamp | None
    precio_salida: float | None
    tamano: float

    @property
    def clave(self) -> tuple:
        return (self.barra_senal_entrada, self.direccion)

    @classmethod
    def desde_ejecucion(
        cls,
        *,
        n: int,
        direccion: str,
        barra_ejecucion_entrada: pd.Timestamp,
        precio_entrada: float,
        barra_ejecucion_salida: pd.Timestamp | None,
        precio_salida: float | None,
        tamano: float,
        indice: pd.DatetimeIndex,
    ) -> "Operacion":
        """Construye desde lo que reporta MT5, retrocediendo a la barra de señal."""
        return cls(
            n=n,
            direccion=direccion,
            barra_senal_entrada=_barra_anterior(barra_ejecucion_entrada, indice),
            barra_ejecucion_entrada=barra_ejecucion_entrada,
            precio_entrada=precio_entrada,
            barra_senal_salida=(
                _barra_anterior(barra_ejecucion_salida, indice)
                if barra_ejecucion_salida is not None
                else None
            ),
            barra_ejecucion_salida=barra_ejecucion_salida,
            precio_salida=precio_salida,
            tamano=tamano,
        )


    @classmethod
    def desde_vectorbt(cls, fila, indice: pd.DatetimeIndex) -> "Operacion":
        """Construye desde una fila de `pf.trades.records_readable`.

        VectorBT ya estampa la barra de SEÑAL en `Entry Timestamp` —el precio
        pagado es el de la siguiente—, así que aquí se avanza en vez de
        retroceder. Es la simetría exacta de `desde_ejecucion`.
        """
        salida = fila["Exit Timestamp"]
        cerrada = pd.notna(salida)
        return cls(
            n=int(fila["Exit Trade Id"]),
            direccion="largo" if fila["Direction"] == "Long" else "corto",
            barra_senal_entrada=fila["Entry Timestamp"],
            barra_ejecucion_entrada=_barra_siguiente(fila["Entry Timestamp"], indice),
            precio_entrada=float(fila["Avg Entry Price"]),
            barra_senal_salida=salida if cerrada else None,
            barra_ejecucion_salida=_barra_siguiente(salida, indice) if cerrada else None,
            precio_salida=float(fila["Avg Exit Price"]) if cerrada else None,
            tamano=float(fila["Size"]),
        )


def _barra_siguiente(barra: pd.Timestamp, indice: pd.DatetimeIndex) -> pd.Timestamp:
    """La barra en la que se ejecuta una señal emitida en `barra`."""
    try:
        pos = indice.get_loc(barra)
    except KeyError:
        raise ValueError(
            f"la barra {barra} no está en el índice del timeframe"
        ) from None
    if pos + 1 >= len(indice):
        raise ValueError(
            f"la barra {barra} es la última del índice y no tiene barra "
            "siguiente en la que ejecutar: el motor debería haber anulado esa señal"
        )
    return indice[pos + 1]


def _barra_anterior(barra: pd.Timestamp, indice: pd.DatetimeIndex) -> pd.Timestamp:
    try:
        pos = indice.get_loc(barra)
    except KeyError:
        raise ValueError(
            f"la barra {barra} no está en el índice del timeframe: la siembra "
            "no coincide con los datos del repo"
        ) from None
    if pos == 0:
        raise ValueError(
            f"la barra {barra} es la primera del índice y no tiene una barra "
            "anterior que pudiera haber generado la señal"
        )
    return indice[pos - 1]


@dataclass(frozen=True)
class Conciliacion:
    emparejadas: list[tuple[Operacion, Operacion]]
    huerfanas_python: list[Operacion]
    huerfanas_mt5: list[Operacion]
    pct_emparejadas: float
    pct_salida_coincide: float
    diagnostico: Diagnostico | None

    @property
    def pct_huerfanas_mt5(self) -> float:
        total = len(self.emparejadas) + len(self.huerfanas_mt5)
        return len(self.huerfanas_mt5) / total if total else 0.0

    @property
    def pasa_la_puerta(self) -> bool:
        if not self.emparejadas:
            return False
        return (
            self.pct_emparejadas >= UMBRAL_EMPAREJADAS
            and self.pct_salida_coincide >= UMBRAL_SALIDA
            and self.pct_huerfanas_mt5 <= UMBRAL_HUERFANAS_MT5
        )


def conciliar(
    python: list[Operacion],
    mt5: list[Operacion],
    indice: pd.DatetimeIndex,
) -> Conciliacion:
    """Empareja las dos listas por barra de señal y clasifica lo que sobra."""
    pendientes: dict[tuple, list[Operacion]] = {}
    for op in mt5:
        pendientes.setdefault(op.clave, []).append(op)

    emparejadas: list[tuple[Operacion, Operacion]] = []
    huerfanas_python: list[Operacion] = []

    for op in python:
        candidatas = pendientes.get(op.clave)
        if candidatas:
            emparejadas.append((op, candidatas.pop(0)))
        else:
            huerfanas_python.append(op)

    huerfanas_mt5 = [op for restantes in pendientes.values() for op in restantes]

    pct_emparejadas = len(emparejadas) / len(python) if python else 0.0
    salidas_ok = sum(
        1 for a, b in emparejadas if a.barra_senal_salida == b.barra_senal_salida
    )
    pct_salida = salidas_ok / len(emparejadas) if emparejadas else 0.0

    return Conciliacion(
        emparejadas=emparejadas,
        huerfanas_python=huerfanas_python,
        huerfanas_mt5=huerfanas_mt5,
        pct_emparejadas=pct_emparejadas,
        pct_salida_coincide=pct_salida,
        diagnostico=_diagnosticar(
            python, mt5, emparejadas, huerfanas_python, huerfanas_mt5, pct_salida, indice
        ),
    )


def _posicion(barra: pd.Timestamp, indice: pd.DatetimeIndex) -> int | None:
    try:
        return indice.get_loc(barra)
    except KeyError:
        return None


def _diagnosticar(
    python: list[Operacion],
    mt5: list[Operacion],
    emparejadas: list[tuple[Operacion, Operacion]],
    huerfanas_python: list[Operacion],
    huerfanas_mt5: list[Operacion],
    pct_salida: float,
    indice: pd.DatetimeIndex,
) -> Diagnostico | None:
    if not huerfanas_python and not huerfanas_mt5 and pct_salida == 1.0:
        return None

    # Desfase constante: nada emparejó, hay las mismas operaciones de los dos
    # lados, y todas están corridas el mismo número de barras.
    if not emparejadas and len(python) == len(mt5) >= 2:
        deltas = set()
        for a, b in zip(
            sorted(python, key=lambda o: o.barra_senal_entrada),
            sorted(mt5, key=lambda o: o.barra_senal_entrada),
        ):
            pa = _posicion(a.barra_senal_entrada, indice)
            pb = _posicion(b.barra_senal_entrada, indice)
            if pa is None or pb is None:
                deltas.clear()
                break
            deltas.add(pb - pa)
        if len(deltas) == 1 and deltas != {0}:
            return Diagnostico.DESFASE_CONSTANTE

    # Las entradas están todas y solo fallan las salidas.
    if not huerfanas_python and not huerfanas_mt5:
        return Diagnostico.SALIDA

    # ¿Las que faltan son exactamente las primeras, o exactamente las últimas?
    if huerfanas_python and not huerfanas_mt5:
        orden = sorted(python, key=lambda o: o.barra_senal_entrada)
        faltan = {id(o) for o in huerfanas_python}
        marcas = [id(o) in faltan for o in orden]
        k = len(huerfanas_python)
        if all(marcas[:k]) and not any(marcas[k:]):
            return Diagnostico.WARM_UP
        if all(marcas[-k:]) and not any(marcas[:-k]):
            return Diagnostico.CORTE_AL_FINAL

    return Diagnostico.AISLADA
