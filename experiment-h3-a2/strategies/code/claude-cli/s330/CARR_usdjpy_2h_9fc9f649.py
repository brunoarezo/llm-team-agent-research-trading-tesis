import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (60, 220, "int"),
    "n_slope": (10, 60, "int"),
    "n_fast": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_slow, n_slope, n_fast, hold_max):
    close = df["close"]

    ma_slow = close.rolling(n_slow).mean()
    ma_slow_prev = ma_slow.shift(n_slope)
    slope = ma_slow - ma_slow_prev

    ma_fast = close.rolling(n_fast).mean()

    carry_regime = (slope > 0).astype(float)
    pullback = (close - ma_fast)
    structure_ok = (close - ma_slow)

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma_slow
    out["ma_slow_prev"] = ma_slow_prev
    out["slope"] = slope
    out["ma_fast"] = ma_fast
    out["carry_regime"] = carry_regime
    out["pullback"] = pullback
    out["structure_ok"] = structure_ok
    return out


def generate_signals(df, n_slow, n_slope, n_fast, hold_max):
    close = df["close"]
    ind = indicators(df, n_slow, n_slope, n_fast, hold_max)

    ma_slow = ind["ma_slow"]
    ma_fast = ind["ma_fast"]
    slope = ind["slope"]

    valid = ma_slow.notna() & ma_fast.notna() & slope.notna()

    carry_positive = slope > 0
    is_pullback = close < ma_fast
    within_structure = close > ma_slow

    entry_cond = valid & carry_positive & is_pullback & within_structure

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    ma_fast_vals = ma_fast.values
    ma_slow_vals = ma_slow.values
    entry_cond_vals = entry_cond.values
    valid_vals = valid.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            resolved = valid_vals[i] and (close_vals[i] > ma_fast_vals[i])
            broken = valid_vals[i] and (close_vals[i] < ma_slow_vals[i])
            timed_out = bars_in_pos >= hold_max

            if resolved or broken or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits