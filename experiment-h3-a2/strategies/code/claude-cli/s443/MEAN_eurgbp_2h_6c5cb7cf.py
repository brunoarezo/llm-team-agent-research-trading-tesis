import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "band_lookback": (20, 180, "int"),
    "entry_frac": (0.1, 0.6, "float"),
    "exit_frac": (0.0, 0.3, "float"),
    "flat_frac": (0.2, 1.2, "float"),
    "max_hold": (10, 50, "int"),
}


def indicators(df, band_lookback, entry_frac, exit_frac, flat_frac, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    roll_max = high.rolling(window=band_lookback, min_periods=band_lookback).max()
    roll_min = low.rolling(window=band_lookback, min_periods=band_lookback).min()

    mid = (roll_max + roll_min) / 2.0
    width = (roll_max - roll_min)

    close_lag = close.shift(band_lookback)
    net_move = (close - close_lag).abs()

    entry_threshold = mid - entry_frac * width
    exit_threshold = mid - exit_frac * width
    flat_threshold = flat_frac * width

    regime_flat = net_move < flat_threshold

    out = pd.DataFrame(index=df.index)
    out["mid"] = mid
    out["width"] = width
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["net_move"] = net_move
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    out["flat_threshold"] = flat_threshold
    out["regime_flat"] = regime_flat.astype(float)
    out["close"] = close
    return out


def generate_signals(df, band_lookback, entry_frac, exit_frac, flat_frac, max_hold):
    ind = indicators(df, band_lookback, entry_frac, exit_frac, flat_frac, max_hold)
    close = df["close"]
    n = len(df)

    valid = ind["width"].notna() & ind["net_move"].notna()

    raw_entry = (close < ind["entry_threshold"]) & (ind["regime_flat"] > 0.5) & valid
    raw_exit_level = (close >= ind["exit_threshold"]) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.values
    exit_level_vals = raw_exit_level.values
    valid_vals = valid.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid_vals[i] and entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            should_exit = (valid_vals[i] and exit_level_vals[i]) or (bars_in_position >= max_hold)
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits