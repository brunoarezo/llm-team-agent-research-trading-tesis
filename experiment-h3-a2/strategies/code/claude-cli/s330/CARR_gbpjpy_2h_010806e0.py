import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (30, 120, "int"),
    "n_low": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_fast, n_slow, n_low, hold_max):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()
    rolling_low = close.rolling(n_low).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["rolling_low"] = rolling_low
    out["dist_to_fast"] = close - sma_fast
    out["dist_slow_to_fast"] = sma_slow - sma_fast
    return out


def generate_signals(df, n_fast, n_slow, n_low, hold_max):
    close = df["close"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()
    rolling_low = close.rolling(n_low).min()

    cond_below_fast = close < sma_fast
    cond_above_slow = close > sma_slow
    cond_is_low = close <= rolling_low

    entries = cond_below_fast & cond_above_slow & cond_is_low
    entries = entries.fillna(False)

    exit_cross = (close > sma_fast).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_cross_arr = exit_cross.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_cross_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits