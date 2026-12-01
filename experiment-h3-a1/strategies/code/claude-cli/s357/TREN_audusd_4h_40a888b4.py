import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ch_len": (10, 60, "int"),
    "range_mult": (0.4, 1.0, "float"),
    "exit_len": (5, 30, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, ch_len, range_mult, exit_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    channel_high = prev_high.rolling(ch_len).max()
    channel_low = prev_low.rolling(ch_len).min()

    exit_channel_low = prev_low.rolling(exit_len).min()

    bar_range = (high - low).shift(1)
    recent_range_mean = bar_range.rolling(ch_len).mean()
    wide_range_mean = bar_range.rolling(ch_len * 3).mean()

    contraction_ratio = recent_range_mean / wide_range_mean

    out = pd.DataFrame(index=df.index)
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    out["exit_channel_low"] = exit_channel_low
    out["recent_range_mean"] = recent_range_mean
    out["wide_range_mean"] = wide_range_mean
    out["contraction_ratio"] = contraction_ratio
    out["close"] = close

    return out


def generate_signals(df, ch_len, range_mult, exit_len, hold_max):
    ind = indicators(df, ch_len, range_mult, exit_len, hold_max)

    breakout = ind["close"] > ind["channel_high"]
    contracted = ind["contraction_ratio"] < range_mult

    entries = breakout & contracted
    entries = entries.fillna(False)

    exit_signal = ind["close"] < ind["exit_channel_low"]
    exit_signal = exit_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits