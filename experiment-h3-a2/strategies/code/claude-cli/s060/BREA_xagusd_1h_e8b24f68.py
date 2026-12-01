import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (25, 80, "int"),
    "atr_n": (10, 45, "int"),
    "atr_median_n": (100, 300, "int"),
    "exit_n": (8, 35, "int"),
    "hold_max": (30, 150, "int"),
}


def indicators(df, donchian_n, atr_n, atr_median_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(exit_n).min()

    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_median = atr.shift(1).rolling(atr_median_n).median()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["activity_ratio"] = atr / atr_median
    return out


def generate_signals(df, donchian_n, atr_n, atr_median_n, exit_n, hold_max):
    close = df["close"]

    ind = indicators(df, donchian_n, atr_n, atr_median_n, exit_n, hold_max)

    breakout = close > ind["donchian_high"]
    active_range = ind["atr"] > ind["atr_median"]

    entries = breakout & active_range
    entries = entries.fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    breakdown = breakdown.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if breakdown_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits