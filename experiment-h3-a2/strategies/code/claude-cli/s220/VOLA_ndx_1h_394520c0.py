import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "hold_max": (3, 20, "int"),
    "tick_ratio_max": (0.5, 1.0, "float"),
}


def indicators(df, atr_n, range_mult, hold_max, tick_ratio_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low)
    close_pos = (close - low) / bar_range.replace(0, np.nan)
    bar_return = close - close.shift(1)

    atr_prev = atr.shift(1)
    is_capitulation = (
        (bar_range > range_mult * atr_prev)
        & (close_pos < 0.25)
        & (bar_return < 0)
    ).fillna(False)

    tick_volume_ratio = volume / volume.shift(1).replace(0, np.nan)

    capitulation_low = low.where(is_capitulation)
    capitulation_high = high.where(is_capitulation)
    capitulation_midpoint = (capitulation_low + capitulation_high) / 2

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    out["is_capitulation"] = is_capitulation
    out["tick_volume_ratio"] = tick_volume_ratio
    out["capitulation_low"] = capitulation_low
    out["capitulation_high"] = capitulation_high
    out["capitulation_midpoint"] = capitulation_midpoint
    return out


def generate_signals(df, atr_n, range_mult, hold_max, tick_ratio_max):
    ind = indicators(df, atr_n, range_mult, hold_max, tick_ratio_max)
    close = df["close"]
    low = df["low"]
    n = len(df)

    is_capitulation_prev = ind["is_capitulation"].shift(1).fillna(False)
    cap_low_prev = ind["capitulation_low"].shift(1)
    tick_ratio = ind["tick_volume_ratio"]

    entry_condition = (
        is_capitulation_prev
        & (tick_ratio < tick_ratio_max)
        & (close >= cap_low_prev)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    cap_midpoint_at_entry = np.nan
    cap_low_at_entry = np.nan

    close_arr = close.values
    low_arr = low.values
    entry_cond_arr = entry_condition.values
    cap_mid_prev_arr = ind["capitulation_midpoint"].shift(1).values
    cap_low_prev_arr = cap_low_prev.values

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                in_position = True
                entry_idx = i
                cap_midpoint_at_entry = cap_mid_prev_arr[i]
                cap_low_at_entry = cap_low_prev_arr[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(cap_midpoint_at_entry)) and (close_arr[i] >= cap_midpoint_at_entry)
            hit_stop = (not np.isnan(cap_low_at_entry)) and (close_arr[i] < cap_low_at_entry)
            time_out = bars_held >= hold_max

            if hit_target or hit_stop or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                cap_midpoint_at_entry = np.nan
                cap_low_at_entry = np.nan

    return entries, exits