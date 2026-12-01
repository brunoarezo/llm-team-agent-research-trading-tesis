import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (8, 40, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "tick_frac": (0.4, 0.9, "float"),
    "hold_max": (4, 30, "int"),
    "stop_frac": (0.1, 0.6, "float"),
}


def indicators(df, lookback, range_mult, tick_frac, hold_max, stop_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = high - low

    avg_range = bar_range.shift(1).rolling(window=lookback, min_periods=lookback).mean()
    avg_volume = volume.shift(1).rolling(window=lookback, min_periods=lookback).mean()

    range_ratio = bar_range / avg_range
    volume_ratio = volume / avg_volume

    close_position = (close - low) / bar_range.replace(0, np.nan)

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["avg_volume"] = avg_volume
    out["range_ratio"] = range_ratio
    out["volume_ratio"] = volume_ratio
    out["close_position"] = close_position
    out["midpoint"] = midpoint
    out["is_down_bar"] = close < open_

    return out


def generate_signals(df, lookback, range_mult, tick_frac, hold_max, stop_frac):
    ind = indicators(df, lookback, range_mult, tick_frac, hold_max, stop_frac)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    valid = ind["avg_range"].notna() & ind["avg_volume"].notna() & ind["bar_range"].gt(0)

    cond_down_wide = ind["is_down_bar"] & (ind["range_ratio"] > range_mult)
    cond_tick_void = ind["volume_ratio"] < tick_frac
    cond_close_low_third = ind["close_position"] < 0.33

    entries_raw = valid & cond_down_wide & cond_tick_void & cond_close_low_third

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_range = np.nan
    entry_midpoint = np.nan
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_low - stop_frac * entry_range
            reverted = close_arr[i] > entry_midpoint
            timed_out = bars_held >= hold_max
            stopped_out = close_arr[i] < stop_level

            if reverted or timed_out or stopped_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if not in_position and entries_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_low = low_arr[i]
            entry_range = high_arr[i] - low_arr[i]
            entry_midpoint = (high_arr[i] + low_arr[i]) / 2.0
            bars_held = 0

    return entries, exits