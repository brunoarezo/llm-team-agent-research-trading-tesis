import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "slope_n": (3, 20, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, fast_n, slow_n, slope_n, max_hold):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()
    slow_slope = slow_ma.diff(slope_n)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_slope"] = slow_slope
    out["ma_diff"] = fast_ma - slow_ma
    return out


def generate_signals(df, fast_n, slow_n, slope_n, max_hold):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()
    slow_slope = slow_ma.diff(slope_n)

    ma_diff = fast_ma - slow_ma
    cross_up = (ma_diff > 0) & (ma_diff.shift(1) <= 0)
    slope_up = slow_slope > 0

    entries = cross_up & slope_up
    entries = entries.fillna(False)

    n = len(close)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_below_fast = close < fast_ma

    for i in range(n):
        if in_position:
            bars_held += 1
            if bool(close_below_fast.iloc[i]) or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue

        if entries.iloc[i]:
            in_position = True
            bars_held = 0

    return entries, exits