import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_fast": (5, 20, "int"),
    "rv_slow": (30, 100, "int"),
    "ratio_in": (1.2, 2.6, "float"),
    "ratio_out": (0.8, 1.3, "float"),
    "hold_max": (8, 35, "int"),
}


def indicators(df, rv_fast, rv_slow, ratio_in, ratio_out, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_short = log_ret.rolling(rv_fast).std()
    rv_long = log_ret.rolling(rv_slow).std()
    ratio = rv_short / rv_long

    window_ret = close / close.shift(rv_fast) - 1.0

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv_short"] = rv_short
    out["rv_long"] = rv_long
    out["ratio"] = ratio
    out["window_ret"] = window_ret
    return out


def generate_signals(df, rv_fast, rv_slow, ratio_in, ratio_out, hold_max):
    ind = indicators(df, rv_fast, rv_slow, ratio_in, ratio_out, hold_max)
    ratio = ind["ratio"]
    window_ret = ind["window_ret"]

    valid = ratio.notna() & window_ret.notna()

    raw_entry = valid & (ratio >= ratio_in) & (window_ret < 0.0)
    raw_exit_ratio = valid & (ratio <= ratio_out)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.to_numpy()
    exit_ratio_vals = raw_exit_ratio.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_ratio_vals[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits