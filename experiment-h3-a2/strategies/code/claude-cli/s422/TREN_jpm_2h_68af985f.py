import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 35, "int"),
    "slow_ma": (35, 130, "int"),
    "slope_lookback": (5, 45, "int"),
}


def indicators(df, fast_ma, slow_ma, slope_lookback):
    close = df["close"]

    fast = close.rolling(window=fast_ma, min_periods=fast_ma).mean()
    slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    slow_ref = slow.shift(slope_lookback)
    slope = slow - slow_ref

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast
    out["slow_ma"] = slow
    out["slow_slope"] = slope
    return out


def generate_signals(df, fast_ma, slow_ma, slope_lookback):
    close = df["close"]

    ind = indicators(df, fast_ma, slow_ma, slope_lookback)
    fast = ind["fast_ma"]
    slow = ind["slow_ma"]
    slope = ind["slow_slope"]

    # Usar solo información de la barra anterior (datos cerrados)
    close_prev = close.shift(1)
    fast_prev = fast.shift(1)
    slow_prev = slow.shift(1)
    slope_prev = slope.shift(1)

    fast_above_slow_prev = fast_prev > slow_prev
    fast_above_slow_prev2 = fast.shift(2) > slow.shift(2)

    entries = (
        (close_prev > fast_prev)
        & fast_above_slow_prev
        & (slope_prev > 0)
    ).fillna(False)

    exit_below_fast = close_prev < fast_prev
    cross_down = fast_above_slow_prev2 & (~fast_above_slow_prev)

    exits = (exit_below_fast | cross_down).fillna(False)

    return entries, exits