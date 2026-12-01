import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "tick_mult": (1.1, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_n, k, tick_mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    low = df["low"]

    ret2 = close / close.shift(2) - 1.0
    ret2_std = ret2.rolling(vol_n, min_periods=vol_n).std()
    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()

    threshold = -k * ret2_std
    tick_ratio = volume / vol_avg
    rejection = close > low

    max_prev2 = close.shift(1).rolling(2, min_periods=2).max()

    out = pd.DataFrame(index=df.index)
    out["ret2"] = ret2
    out["ret2_std"] = ret2_std
    out["threshold"] = threshold
    out["tick_ratio"] = tick_ratio
    out["rejection"] = rejection.astype(float)
    out["max_prev2"] = max_prev2
    return out


def generate_signals(df, vol_n, k, tick_mult, hold_max):
    close = df["close"]
    ind = indicators(df, vol_n, k, tick_mult, hold_max)

    cond_shift = ind["ret2"] < ind["threshold"]
    cond_tick = ind["tick_ratio"] > tick_mult
    cond_rejection = ind["rejection"] > 0.5
    valid = ind["ret2_std"].notna() & ind["tick_ratio"].notna() & ind["max_prev2"].notna()

    entries_raw = cond_shift & cond_tick & cond_rejection & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    exit_level = np.nan

    close_vals = close.values
    max_prev2_vals = ind["max_prev2"].values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close_vals[i] > exit_level or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                exit_level = np.nan
            continue

        if entries_raw_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            exit_level = max_prev2_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits