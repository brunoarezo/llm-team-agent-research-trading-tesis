import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_l": (100, 300, "int"),
    "slope_n": (10, 60, "int"),
    "drop": (0.01, 0.06, "float"),
    "n_s": (15, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_l, slope_n, drop, n_s, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_l = close.rolling(n_l, min_periods=n_l).mean()
    ma_l_ref = ma_l.shift(slope_n)
    ma_l_slope = ma_l - ma_l_ref

    ma_s = close.rolling(n_s, min_periods=n_s).mean()
    sd_s = close.rolling(n_s, min_periods=n_s).std()

    drop_threshold = ma_l * (1.0 - drop)
    band_threshold = ma_s - 2.0 * sd_s

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["ma_l"] = ma_l
    out["ma_l_slope"] = ma_l_slope
    out["ma_s"] = ma_s
    out["sd_s"] = sd_s
    out["drop_threshold"] = drop_threshold
    out["band_threshold"] = band_threshold
    out["close_pos_in_range"] = close_pos_in_range
    return out


def generate_signals(df, n_l, slope_n, drop, n_s, hold_max):
    close = df["close"]
    ind = indicators(df, n_l, slope_n, drop, n_s, hold_max)

    trend_up = ind["ma_l_slope"] > 0
    deep_pullback = (close < ind["drop_threshold"]) | (close < ind["band_threshold"])
    not_free_fall = ind["close_pos_in_range"] > 0.25

    valid = ind["ma_l"].notna() & ind["ma_l_slope"].notna() & ind["ma_s"].notna() & ind["sd_s"].notna()

    entries_raw = trend_up & deep_pullback & not_free_fall & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    ma_s_vals = ind["ma_s"].values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            exit_signal = False
            if not np.isnan(ma_s_vals[i]) and close_vals[i] >= ma_s_vals[i]:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits