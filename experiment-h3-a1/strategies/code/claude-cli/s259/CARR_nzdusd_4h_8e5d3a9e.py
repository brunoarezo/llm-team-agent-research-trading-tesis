import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "pullback_n": (3, 15, "int"),
    "recapture_frac": (0.15, 0.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_long, pullback_n, recapture_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()

    close_lag = close.shift(pullback_n)

    rolling_low_n = low.rolling(window=pullback_n, min_periods=pullback_n).min()
    is_min_of_window = (low <= rolling_low_n)

    bar_range = (high - low)
    recapture_ratio = (close - low) / bar_range.replace(0, np.nan)

    rolling_high_prev = high.shift(1).rolling(window=pullback_n, min_periods=pullback_n).max()

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma
    out["close_lag_pullback"] = close_lag
    out["rolling_low_n"] = rolling_low_n
    out["recapture_ratio"] = recapture_ratio
    out["rolling_high_prev_n"] = rolling_high_prev
    out["carry_structure_intact"] = close > ma

    return out


def generate_signals(df, ma_long, pullback_n, recapture_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, ma_long, pullback_n, recapture_frac, hold_max)

    ma = ind["ma_long"]
    carry_intact = ind["carry_structure_intact"]

    close_lag = close.shift(pullback_n)
    rolling_low_n = ind["rolling_low_n"]
    recapture_ratio = ind["recapture_ratio"]
    rolling_high_prev = ind["rolling_high_prev_n"]

    pullback_condition = close < close_lag
    is_lowest_of_window = low <= rolling_low_n
    recapture_condition = recapture_ratio > recapture_frac

    valid = ma.notna() & close_lag.notna() & rolling_low_n.notna() & recapture_ratio.notna()

    entries = (
        carry_intact
        & pullback_condition
        & is_lowest_of_window
        & recapture_condition
        & valid
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    target_arr = rolling_high_prev.to_numpy()

    in_position = False
    position_end = -1
    target_level = np.nan

    exit_flags = np.zeros(n, dtype=bool)
    entry_flags = entries.to_numpy()

    i = 0
    while i < n:
        if not in_position:
            if entry_flags[i]:
                in_position = True
                target_level = target_arr[i]
                bars_held = 0
                j = i + 1
                while j < n:
                    bars_held += 1
                    hit_target = (not np.isnan(target_level)) and (close_arr[j] > target_level)
                    hit_structure_break = (not np.isnan(ma_arr[j])) and (close_arr[j] < ma_arr[j])
                    hit_time = bars_held >= hold_max
                    if hit_target or hit_structure_break or hit_time:
                        exit_flags[j] = True
                        in_position = False
                        i = j
                        break
                    j += 1
                else:
                    in_position = False
                    i = j - 1
        i += 1

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits