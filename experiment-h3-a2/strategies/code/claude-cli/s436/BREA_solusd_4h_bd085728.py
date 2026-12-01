import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_bars": (10, 70, "int"),
    "exit_bars": (4, 20, "int"),
    "vol_mult": (0.8, 2.0, "float"),
    "max_hold": (8, 40, "int"),
}


def indicators(df, break_bars, exit_bars, vol_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prior_high_max = high.shift(1).rolling(window=break_bars, min_periods=break_bars).max()
    vol_median_50 = volume.rolling(window=50, min_periods=50).median()
    exit_low_min = low.shift(1).rolling(window=exit_bars, min_periods=exit_bars).min()

    breakout_strength = close - prior_high_max
    volume_ratio = volume / vol_median_50

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["vol_median_50"] = vol_median_50
    out["volume_ratio"] = volume_ratio
    out["breakout_strength"] = breakout_strength
    out["exit_low_min"] = exit_low_min
    return out


def generate_signals(df, break_bars, exit_bars, vol_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prior_high_max = high.shift(1).rolling(window=break_bars, min_periods=break_bars).max()
    vol_median_50 = volume.rolling(window=50, min_periods=50).median()
    exit_low_min = low.shift(1).rolling(window=exit_bars, min_periods=exit_bars).min()

    breakout_cond = close > prior_high_max
    volume_cond = volume > (vol_mult * vol_median_50)

    raw_entry = (breakout_cond & volume_cond).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    exit_low_vals = exit_low_min.values
    raw_entry_vals = raw_entry.values
    close_vals = close.values

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_level = exit_low_vals[i]
            hit_channel_exit = (not math.isnan(exit_level)) and (close_vals[i] < exit_level)
            hit_time_exit = bars_held >= max_hold
            if hit_channel_exit or hit_time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits