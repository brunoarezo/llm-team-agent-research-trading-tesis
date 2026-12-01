import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_period, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    atr = bar_range.rolling(atr_period).mean().shift(1)

    close_prev = close.shift(1)

    close_threshold = low + close_pos * bar_range

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["atr"] = atr
    out["close_prev"] = close_prev
    out["close_threshold"] = close_threshold
    out["range_ratio"] = bar_range / atr
    return out


def generate_signals(df, atr_period, range_mult, close_pos, hold_bars):
    ind = indicators(df, atr_period, range_mult, close_pos, hold_bars)

    bar_range = ind["bar_range"]
    atr = ind["atr"]
    close_prev = ind["close_prev"]
    close_threshold = ind["close_threshold"]
    close = df["close"]

    extreme_range = bar_range > range_mult * atr
    strong_close = close > close_threshold
    bearish_bar = close < close_prev

    entries = extreme_range & strong_close & bearish_bar
    entries = entries.fillna(False)

    normal_range = bar_range < atr
    normal_range = normal_range.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    normal_arr = normal_range.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if normal_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits