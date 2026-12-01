import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_slow": (60, 240, "int"),
    "n_fast": (10, 60, "int"),
    "n_atr": (7, 30, "int"),
    "k_pullback": (0.2, 2.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_slow, n_fast, n_atr, k_pullback, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(n_slow).mean()
    sma_fast = close.rolling(n_fast).mean()

    rolling_high_fast = high.rolling(n_fast).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    pullback = rolling_high_fast - close
    pullback_threshold = k_pullback * atr

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["rolling_high_fast"] = rolling_high_fast
    out["atr"] = atr
    out["pullback"] = pullback
    out["pullback_threshold"] = pullback_threshold
    return out


def generate_signals(df, n_slow, n_fast, n_atr, k_pullback, hold_max):
    ind = indicators(df, n_slow, n_fast, n_atr, k_pullback, hold_max)
    close = df["close"]

    above_slow = close > ind["sma_slow"]
    above_fast = close > ind["sma_fast"]
    shallow_pullback = ind["pullback"] < ind["pullback_threshold"]

    entries = (above_slow & above_fast & shallow_pullback).fillna(False)

    below_fast = (close < ind["sma_fast"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    below_fast_arr = below_fast.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if below_fast_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits