import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (30, 100, "int"),
    "pull_frac": (0.1, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_fast, n_slow, pull_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_fast = close.rolling(n_fast).mean()
    ma_slow = close.rolling(n_slow).mean()
    ma_slow_past = ma_slow.shift(n_slow)
    slope_long = ma_slow - ma_slow_past

    roll_low_fast = low.rolling(n_fast).min()
    roll_high_fast = high.rolling(n_fast).max()
    range_fast = roll_high_fast - roll_low_fast
    pullback_floor = roll_low_fast + pull_frac * range_fast

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["slope_long"] = slope_long
    out["roll_low_fast"] = roll_low_fast
    out["range_fast"] = range_fast
    out["pullback_floor"] = pullback_floor
    out["close"] = close
    return out


def generate_signals(df, n_fast, n_slow, pull_frac, hold_max):
    ind = indicators(df, n_fast, n_slow, pull_frac, hold_max)
    close = df["close"]

    slope_positive = ind["slope_long"] > 0
    shallow_pullback = (close < ind["ma_fast"]) & (close > ind["ma_slow"])
    no_deep_new_low = close > ind["pullback_floor"]

    raw_entry = slope_positive & shallow_pullback & no_deep_new_low
    raw_entry = raw_entry.fillna(False)

    resolved = close > ind["ma_fast"]
    carry_break = close < ind["ma_slow"]
    raw_exit_signal = (resolved | carry_break).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = raw_entry.to_numpy()
    exit_vals = raw_exit_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits