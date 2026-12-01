"""Monkey test: ¿el timing de la estrategia tiene mérito, o cualquiera lo logra?

Gate 5 de decisions/0006. Se importa el método del repo preview, no su umbral
ni su número de simulaciones (decisions/0004): ambos se fijan aquí a partir de
nuestro propio diseño.

QUÉ COMPARA, Y POR QUÉ ASÍ
    Se generan estrategias aleatorias con **la misma cantidad de operaciones y
    las mismas duraciones** que la real, pero con entradas al azar. Así lo único
    que cambia es el timing.

    Conservar la estructura es lo que hace justa la comparación. Si los monos
    operaran una cantidad distinta de veces, o mantuvieran las posiciones otro
    tiempo, la diferencia podría venir de la exposición al mercado y no de la
    habilidad — en un tramo alcista, estar más tiempo comprado gana solo por
    eso.

    El p-valor es la fracción de monos que iguala o supera a la estrategia. Un
    p-valor alto significa que el azar reproduce el resultado con facilidad.

SESGO CONOCIDO
    En un mercado con tendencia sostenida, los monos comprados también ganan, y
    el test castiga sistemáticamente a las estrategias largas. Es una propiedad
    del método, no un defecto de la implementación: conviene leer el p-valor
    junto con la dirección de la estrategia y el régimen del tramo.

MISMO MOTOR PARA AMBOS
    Los monos se evalúan con el mismo precio de ejecución (apertura de la barra
    siguiente) y los mismos costes que la estrategia. Medirlos con motores
    distintos invalidaría la comparación.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import vectorbt as vbt

from team_agent.backtesting.engine import _FREQ, _execution_price
from team_agent.config.costs import cost_for

# Simulaciones por defecto. Con 200, la resolución del p-valor es 0,005, de
# sobra para un umbral en el entorno de 0,05.
DEFAULT_N_MONKEYS = 200


@dataclass(frozen=True)
class MonkeyResult:
    p_value: float
    n_monkeys: int
    strategy_return: float
    monkey_median_return: float
    monkey_best_return: float

    @property
    def beats_chance(self) -> bool:
        """Criterio informativo; el umbral vinculante vive en la configuración."""
        return self.p_value < 0.05


def _trade_durations(pf: vbt.Portfolio) -> np.ndarray:
    """Duración de cada operación, en barras."""
    rec = pf.trades.records
    if len(rec) == 0:
        return np.array([], dtype=int)
    return np.maximum(rec["exit_idx"] - rec["entry_idx"], 1).astype(int)


def _random_signals(
    n_bars: int, durations: np.ndarray, n_monkeys: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Matrices de entradas y salidas (barras x monos) con timing aleatorio."""
    entries = np.zeros((n_bars, n_monkeys), dtype=bool)
    exits = np.zeros((n_bars, n_monkeys), dtype=bool)
    n_trades = len(durations)

    for m in range(n_monkeys):
        # Se remuestrean las duraciones para no reproducir también su orden.
        dur = rng.permutation(durations)
        starts = rng.choice(n_bars - 1, size=n_trades, replace=False)
        ends = np.minimum(starts + dur, n_bars - 1)
        entries[starts, m] = True
        exits[ends, m] = True
    return entries, exits


def monkey_test(
    ohlcv: pd.DataFrame,
    strategy_portfolio: vbt.Portfolio,
    symbol: str,
    timeframe: str,
    n_monkeys: int = DEFAULT_N_MONKEYS,
    seed: int = 0,
) -> MonkeyResult:
    """Compara la estrategia contra monos de su misma estructura.

    `seed` es obligatorio en la práctica: sin él, re-correr el test y quedarse
    con el resultado favorable sería selección por remuestreo.
    """
    durations = _trade_durations(strategy_portfolio)
    if len(durations) == 0:
        raise ValueError("La estrategia no tiene operaciones que comparar.")
    n_bars = len(ohlcv)
    if len(durations) >= n_bars - 1:
        raise ValueError(
            f"Más operaciones ({len(durations)}) que barras disponibles ({n_bars})."
        )

    rng = np.random.default_rng(seed)
    entries, exits = _random_signals(n_bars, durations, n_monkeys, rng)

    price = _execution_price(ohlcv)
    executable = price.notna().to_numpy()
    entries &= executable[:, None]
    exits &= executable[:, None]

    columns = pd.RangeIndex(n_monkeys, name="monkey")
    monkeys = vbt.Portfolio.from_signals(
        close=pd.DataFrame(
            np.repeat(ohlcv["close"].to_numpy()[:, None], n_monkeys, axis=1),
            index=ohlcv.index,
            columns=columns,
        ),
        entries=pd.DataFrame(entries, index=ohlcv.index, columns=columns),
        exits=pd.DataFrame(exits, index=ohlcv.index, columns=columns),
        price=pd.DataFrame(
            np.repeat(price.to_numpy()[:, None], n_monkeys, axis=1),
            index=ohlcv.index,
            columns=columns,
        ),
        fees=cost_for(symbol).fees,
        freq=_FREQ[timeframe],
    )

    monkey_returns = monkeys.total_return().to_numpy(dtype=float)
    strategy_return = float(strategy_portfolio.total_return())

    return MonkeyResult(
        p_value=float(np.mean(monkey_returns >= strategy_return)),
        n_monkeys=n_monkeys,
        strategy_return=strategy_return,
        monkey_median_return=float(np.median(monkey_returns)),
        monkey_best_return=float(np.max(monkey_returns)),
    )
