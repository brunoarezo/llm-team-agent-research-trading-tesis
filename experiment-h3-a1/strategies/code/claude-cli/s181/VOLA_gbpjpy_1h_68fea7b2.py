import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, donchian_n, atr_n, atr_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    donchian_high = high.rolling(donchian_n).max().shift(1)
    exit_low = low.rolling(exit_n).min().shift(1)

    bar_range = high - low
    atr_threshold = atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    out["bar_range"] = bar_range
    out["atr_threshold"] = atr_threshold
    return out


def generate_signals(df, donchian_n, atr_n, atr_mult, exit_n, hold_max):
    ind = indicators(df, donchian_n, atr_n, atr_mult, exit_n, hold_max)
    close = df["close"]

    breakout_level = ind["donchian_high"]
    range_expansion = ind["bar_range"] > ind["atr_threshold"]

    raw_entry = (close > breakout_level) & range_expansion
    raw_entry = raw_entry.fillna(False)

    exit_low = ind["exit_low"]
    raw_exit_signal = (close < exit_low).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.to_numpy()
    exit_signal_vals = raw_exit_signal.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_signal_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits