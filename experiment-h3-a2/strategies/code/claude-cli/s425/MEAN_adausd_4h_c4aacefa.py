import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_entry": (-3.0, -1.0, "float"),
    "z_exit": (-1.0, 1.0, "float"),
    "wick_ratio": (0.3, 0.8, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, lookback, z_entry, z_exit, wick_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mean = close.rolling(lookback).mean()
    std = close.rolling(lookback).std()
    z = (close - mean) / std.replace(0, np.nan)

    rolling_min_low = low.rolling(lookback).min()
    is_extreme_low = (low <= rolling_min_low)

    rng = high - low
    close_pos = (close - low) / rng.replace(0, np.nan)

    median_rng = rng.rolling(lookback).median()
    range_ratio = rng / median_rng.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["z"] = z
    out["rolling_min_low"] = rolling_min_low
    out["is_extreme_low"] = is_extreme_low.astype(float)
    out["range"] = rng
    out["close_pos"] = close_pos
    out["median_range"] = median_rng
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, lookback, z_entry, z_exit, wick_ratio, hold_max):
    ind = indicators(df, lookback, z_entry, z_exit, wick_ratio, hold_max)

    z = ind["z"]
    is_extreme_low = ind["is_extreme_low"] >= 1.0
    close_pos = ind["close_pos"]
    range_ratio = ind["range_ratio"]

    cond_z = z <= z_entry
    cond_extreme = is_extreme_low
    cond_wick = close_pos >= wick_ratio
    cond_range = range_ratio > 1.0

    raw_entry_signal = cond_z & cond_extreme & cond_wick & cond_range
    raw_entry_signal = raw_entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    z_vals = z.values
    signal_vals = raw_entry_signal.values

    for i in range(n):
        if in_position:
            bars_held += 1
            zi = z_vals[i]
            time_exit = bars_held >= hold_max
            z_exit_hit = (not np.isnan(zi)) and (zi >= z_exit)
            if time_exit or z_exit_hit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if i > 0 and signal_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits