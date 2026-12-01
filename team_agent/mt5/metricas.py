"""Las nueve métricas, recalculadas desde una lista de operaciones.

Fuente: decisions/0059.

POR QUÉ NO SE LEEN DEL INFORME DE MT5
    El Strategy Tester reporta su propio Sharpe, con otra convención de
    anualización y otra definición de retorno. Leerlo de ahí mostraría una
    divergencia contra el motor propio que no existe, y el bucle de iteración
    iría a perseguirla.

    Así que las dos listas de operaciones —la de Python y la de MT5— pasan por
    esta misma función. Cualquier diferencia que quede es diferencia de
    operaciones, que es lo único que se está midiendo.

CÓMO SE RECONSTRUYE LA CURVA
    Se replica lo que hace VectorBT: efectivo más posición valorada al cierre de
    cada barra. La entrada consume `tamaño × precio × (1 + coste)` y la salida
    devuelve `tamaño × precio × (1 − coste)`, con el coste por lado de
    config/costs.py.

    El capital inicial por defecto es 100 porque es el de VectorBT: con otro, el
    `expectancy` —que es una cifra absoluta, no un porcentaje— no sería
    comparable con lo que ya está en `backtest_results`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from team_agent.mt5.conciliar import Operacion

# El mismo capital inicial que usa VectorBT por defecto.
CAPITAL_INICIAL = 100.0

# Base de anualización de VectorBT.
_ANIO = pd.Timedelta("365 days")

_FREQ = {"15min": "15min", "30min": "30min", "1h": "1h", "2h": "2h", "4h": "4h"}


@dataclass(frozen=True)
class Metricas:
    n_trades: int
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    total_return: float
    win_rate: float
    profit_factor: float
    expectancy: float


def curva_equity(
    operaciones: list[Operacion],
    ohlcv: pd.DataFrame,
    fees: float,
    capital_inicial: float = CAPITAL_INICIAL,
) -> pd.Series:
    """Equity barra a barra, normalizada a 1,0 en el arranque."""
    entradas: dict[pd.Timestamp, list[Operacion]] = {}
    salidas: dict[pd.Timestamp, list[Operacion]] = {}
    for op in operaciones:
        entradas.setdefault(op.barra_ejecucion_entrada, []).append(op)
        if op.barra_ejecucion_salida is not None:
            salidas.setdefault(op.barra_ejecucion_salida, []).append(op)

    efectivo = capital_inicial
    posicion = 0.0
    valores = np.empty(len(ohlcv), dtype=float)
    cierres = ohlcv["close"].to_numpy(dtype=float)

    for i, barra in enumerate(ohlcv.index):
        # Las salidas primero: liberan el efectivo que una entrada de la misma
        # barra podría necesitar.
        for op in salidas.get(barra, ()):
            efectivo += op.tamano * op.precio_salida * (1 - fees)
            posicion -= op.tamano
        for op in entradas.get(barra, ()):
            efectivo -= op.tamano * op.precio_entrada * (1 + fees)
            posicion += op.tamano
        valores[i] = efectivo + posicion * cierres[i]

    return pd.Series(valores / capital_inicial, index=ohlcv.index)


def normalizar_al_capital_base(
    operaciones: list[Operacion], deposito: float
) -> list[Operacion]:
    """Reescala los tamaños de MT5 al capital inicial de VectorBT.

    MT5 no puede operar con un depósito de 100: el lote al 100% del nocional
    redondearía a cero (ver `terminal.ini_tester`). Corre con un depósito
    realista y aquí se divide el tamaño por el factor de escala.

    Las razones —Sharpe, drawdown, retorno, profit factor— son invariantes de
    escala y no necesitarían esto. El `expectancy` es una cifra absoluta y sí:
    sin normalizar saldría mil veces el de Python y parecería otra estrategia.
    """
    if deposito <= 0:
        raise ValueError(f"el depósito debe ser positivo, es {deposito}")
    factor = CAPITAL_INICIAL / deposito
    return [
        Operacion(**{**op.__dict__, "tamano": op.tamano * factor}) for op in operaciones
    ]


def pnl(op: Operacion, fees: float) -> float:
    """Resultado neto de una operación, en unidades del capital inicial."""
    if op.precio_salida is None:
        return float("nan")
    entrada = op.tamano * op.precio_entrada * (1 + fees)
    salida = op.tamano * op.precio_salida * (1 - fees)
    return salida - entrada


def calcular(
    operaciones: list[Operacion],
    ohlcv: pd.DataFrame,
    timeframe: str,
    fees: float,
    capital_inicial: float = CAPITAL_INICIAL,
) -> Metricas:
    """Las nueve métricas del `BacktestResult` de engine.py."""
    if timeframe not in _FREQ:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}. Usar {tuple(_FREQ)}.")

    cerradas = [op for op in operaciones if op.precio_salida is not None]
    n = len(cerradas)
    if n == 0:
        return Metricas(0, *(float("nan"),) * 4, 0.0, *(float("nan"),) * 3)

    curva = curva_equity(operaciones, ohlcv, fees, capital_inicial)
    # El primer retorno se mide contra el capital inicial, no contra la primera
    # barra: si se opera en la barra 0, ese movimiento cuenta.
    retornos = pd.concat([pd.Series([1.0]), curva]).pct_change().dropna()

    total_return = float(curva.iloc[-1] - 1.0)
    max_dd = float((curva / curva.cummax() - 1.0).min())

    por_anio = _ANIO / pd.Timedelta(_FREQ[timeframe])
    media = float(retornos.mean())
    desvio = float(retornos.std(ddof=1))
    # Solo el lado malo, promediado sobre TODOS los periodos: es la definición
    # de VectorBT, y usar solo los negativos daría un Sortino más alto.
    bajista = float(np.sqrt(np.mean(np.minimum(retornos.to_numpy(), 0.0) ** 2)))

    sharpe = media / desvio * np.sqrt(por_anio) if desvio > 0 else float("nan")
    sortino = media / bajista * np.sqrt(por_anio) if bajista > 0 else float("nan")

    anios = len(retornos) / por_anio
    anualizado = (1.0 + total_return) ** (1.0 / anios) - 1.0 if anios > 0 else float("nan")
    calmar = anualizado / abs(max_dd) if max_dd < 0 else float("nan")

    resultados = np.array([pnl(op, fees) for op in cerradas], dtype=float)
    ganadoras = resultados[resultados > 0]
    perdidas = float(-resultados[resultados < 0].sum())

    return Metricas(
        n_trades=n,
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        calmar_ratio=float(calmar),
        max_drawdown=max_dd,
        total_return=total_return,
        win_rate=len(ganadoras) / n,
        # Sin pérdidas brutas el profit factor es infinito, no un número grande.
        profit_factor=float(ganadoras.sum()) / perdidas if perdidas > 0 else float("inf"),
        expectancy=float(resultados.mean()),
    )
