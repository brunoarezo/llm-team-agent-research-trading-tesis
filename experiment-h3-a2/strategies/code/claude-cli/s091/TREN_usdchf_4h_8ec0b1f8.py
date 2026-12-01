import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "slope_n": (3, 20, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, fast_n, slow_n, slope_n, exit_n):
    close = df["close"]

    sma_fast = close.rolling(fast_n).mean()
    sma_slow = close.rolling(slow_n).mean()

    slope_slow = sma_slow - sma_slow.shift(slope_n)

    stop_level = df["low"].shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slope_slow"] = slope_slow
    out["stop_level"] = stop_level
    return out


def generate_signals(df, fast_n, slow_n, slope_n, exit_n):
    ind = indicators(df, fast_n, slow_n, slope_n, exit_n)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    slope_slow = ind["slope_slow"]
    stop_level = ind["stop_level"]

    trend_up = sma_fast > sma_slow
    slope_up = slope_slow > 0
    slope_down = slope_slow < 0

    long_condition = trend_up & slope_up

    # Entrada en la barra siguiente a que se cumplan ambas condiciones
    entries = long_condition.shift(1).fillna(False)

    trend_down = sma_fast < sma_slow
    exit_condition = trend_down | slope_down
    stop_hit = df["close"] < stop_level

    exits = (exit_condition | stop_hit).shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits