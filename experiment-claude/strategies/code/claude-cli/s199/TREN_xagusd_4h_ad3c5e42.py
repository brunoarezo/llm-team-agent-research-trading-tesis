import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "exit_n": (5, 30, "int"),
    "sma_n": (20, 100, "int"),
    "slope_n": (5, 40, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, don_n, exit_n, sma_n, slope_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(don_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    sma = close.rolling(sma_n).mean()
    sma_prev = sma.shift(slope_n)
    sma_slope = sma - sma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma"] = sma
    out["sma_shifted"] = sma_prev
    out["sma_slope"] = sma_slope
    return out


def generate_signals(df, don_n, exit_n, sma_n, slope_n, hold_max):
    ind = indicators(df, don_n, exit_n, sma_n, slope_n, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    slope_positive = ind["sma_slope"] > 0

    entries = (breakout & slope_positive).fillna(False)

    exit_breakdown = (close < ind["donchian_low_exit"]).fillna(False)

    entries_arr = entries.to_numpy()
    exit_breakdown_arr = exit_breakdown.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_breakdown_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits