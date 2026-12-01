import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (24, 200, "int"),
    "z_entrada": (1.5, 4.0, "float"),
    "lookback_min": (6, 60, "int"),
    "hold_max": (2, 30, "int"),
}


def indicators(df, vol_window, z_entrada, lookback_min, hold_max):
    close = df["close"]
    low = df["low"]

    r = close / close.shift(1) - 1.0
    sigma = r.rolling(vol_window).std().shift(1)
    z = r / sigma

    rolling_min_low = low.rolling(lookback_min).min()
    is_local_min = (low <= rolling_min_low)

    out = pd.DataFrame(index=df.index)
    out["ret"] = r
    out["sigma"] = sigma
    out["z"] = z
    out["rolling_min_low"] = rolling_min_low
    out["is_local_min"] = is_local_min
    return out


def generate_signals(df, vol_window, z_entrada, lookback_min, hold_max):
    close = df["close"]
    low = df["low"]

    r = close / close.shift(1) - 1.0
    sigma = r.rolling(vol_window).std().shift(1)

    extreme_drop = r <= -z_entrada * sigma
    rolling_min_low = low.rolling(lookback_min).min()
    is_local_min = (low <= rolling_min_low)

    raw_entry = extreme_drop & is_local_min & sigma.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    prev_close_at_entry = np.nan

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and i >= 1:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                prev_close_at_entry = close_vals[i - 1]
        else:
            recovered = close_vals[i] > prev_close_at_entry
            time_up = (i - entry_idx) >= hold_max
            if recovered or time_up:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                prev_close_at_entry = np.nan

    return entries, exits