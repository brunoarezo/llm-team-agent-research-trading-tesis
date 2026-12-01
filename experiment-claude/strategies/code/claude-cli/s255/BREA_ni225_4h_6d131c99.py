import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (15, 60, "int"),
    "n_exit": (5, 30, "int"),
    "range_mult": (0.8, 2.5, "float"),
    "n_range_avg": (10, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_breakout, n_exit, range_mult, n_range_avg, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prior_high = high.shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()
    prior_low = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    bar_range = high - low
    avg_range = bar_range.shift(1).rolling(window=n_range_avg, min_periods=n_range_avg).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = bar_range / avg_range
    out["range_threshold"] = avg_range * range_mult
    return out


def generate_signals(df, n_breakout, n_exit, range_mult, n_range_avg, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prior_high = high.shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()
    prior_low = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    bar_range = high - low
    avg_range = bar_range.shift(1).rolling(window=n_range_avg, min_periods=n_range_avg).mean()

    breakout_level = close > prior_high
    expansion = bar_range > (avg_range * range_mult)

    entries = (breakout_level & expansion).fillna(False)

    exit_break = (close < prior_low).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_break_arr = exit_break.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_break_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits