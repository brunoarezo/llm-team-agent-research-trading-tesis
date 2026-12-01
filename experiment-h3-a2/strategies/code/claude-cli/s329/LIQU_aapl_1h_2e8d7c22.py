import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (50, 150, "int"),
    "k": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "vol_avg_window": (20, 80, "int"),
    "hold_max": (3, 14, "int"),
}


def indicators(df, vol_window, k, vol_mult, vol_avg_window, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_window, min_periods=vol_window).std()
    threshold = -k * ret_std

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    vol_avg = volume.rolling(vol_avg_window, min_periods=vol_avg_window).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["threshold"] = threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, vol_window, k, vol_mult, vol_avg_window, hold_max):
    ind = indicators(df, vol_window, k, vol_mult, vol_avg_window, hold_max)

    ret = ind["ret"]
    threshold = ind["threshold"]
    close_pos_in_range = ind["close_pos_in_range"]
    vol_ratio = ind["vol_ratio"]

    cond_drop = ret < threshold
    cond_lower_quartile = close_pos_in_range <= 0.25
    cond_volume = vol_ratio > vol_mult

    entries = cond_drop & cond_lower_quartile & cond_volume
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close.iloc[i] > entry_bar_high or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan
                continue

        if not in_position and entries.iloc[i]:
            in_position = True
            entry_idx = i
            entry_bar_high = high.iloc[i]

    return entries, exits