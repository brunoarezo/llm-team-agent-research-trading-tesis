import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "slow_n": (60, 300, "int"),    # periodo de la media lenta que define la tendencia de fondo
    "fast_n": (10, 60, "int"),     # periodo de la media rapida usada para entrar/salir
    "slope_n": (5, 40, "int"),     # barras hacia atras para medir la pendiente de la media lenta
    "max_hold": (20, 200, "int"),  # barras maximas desde la ultima señal de entrada antes de forzar salida
}


def indicators(df, slow_n, fast_n, slope_n, max_hold):
    close = df["close"]

    sma_slow = close.rolling(window=slow_n, min_periods=slow_n).mean()
    sma_fast = close.rolling(window=fast_n, min_periods=fast_n).mean()
    sma_slow_shifted = sma_slow.shift(slope_n)
    slope = sma_slow - sma_slow_shifted

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["sma_slow_shifted"] = sma_slow_shifted
    out["slope"] = slope
    out["dist_close_fast"] = close - sma_fast

    return out


def generate_signals(df, slow_n, fast_n, slope_n, max_hold):
    close = df["close"]
    ind = indicators(df, slow_n, fast_n, slope_n, max_hold)

    sma_slow = ind["sma_slow"]
    sma_fast = ind["sma_fast"]
    slope = ind["slope"]

    close_prev = close.shift(1)
    sma_fast_prev = sma_fast.shift(1)

    trend_up = (close > sma_slow) & (slope > 0)
    cross_up = (close > sma_fast) & (close_prev <= sma_fast_prev)

    entries = (trend_up & cross_up).fillna(False)

    # Salida por cruce rapido: primer cierre por debajo de la media corta
    cross_down = (close < sma_fast).fillna(False)

    # Salida por tiempo maximo en la operacion, contado desde la ultima entrada
    n = len(df)
    bar_pos = np.arange(n)
    entry_flags = entries.to_numpy()
    last_entry_pos = np.where(entry_flags, bar_pos, -1)
    last_entry_pos = pd.Series(last_entry_pos, index=df.index).replace(-1, np.nan).ffill()

    bars_since_entry = pd.Series(bar_pos, index=df.index) - last_entry_pos
    max_hold_exit = (bars_since_entry >= max_hold).fillna(False)

    exits = (cross_down | max_hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits