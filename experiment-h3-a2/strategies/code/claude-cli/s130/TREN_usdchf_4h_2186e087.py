import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "slope_n": (3, 20, "int"),
    "stop_n": (5, 40, "int"),
}


def indicators(df, fast_n, slow_n, slope_n, stop_n):
    close = df["close"]

    sma_fast = close.rolling(fast_n).mean()
    sma_slow = close.rolling(slow_n).mean()

    slope_slow = (sma_slow - sma_slow.shift(slope_n)) / slope_n

    stop_level = close.rolling(stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slope_slow"] = slope_slow
    out["stop_level"] = stop_level

    return out


def generate_signals(df, fast_n, slow_n, slope_n, stop_n):
    ind = indicators(df, fast_n, slow_n, slope_n, stop_n)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    slope_slow = ind["slope_slow"]
    stop_level = ind["stop_level"]

    close = df["close"]

    fast_above = sma_fast > sma_slow
    fast_above_prev = fast_above.shift(1)

    cross_up = fast_above & (~fast_above_prev.fillna(False))
    cross_down = (~fast_above) & fast_above_prev.fillna(False)

    entries = cross_up & (slope_slow > 0)

    stop_break = close < stop_level.shift(1)

    exits = cross_down | stop_break

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits