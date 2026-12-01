import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "bb_len": (10, 40, "int"),
    "bb_k": (1.2, 3.0, "float"),
    "tick_mult": (1.1, 3.0, "float"),
    "pos_thresh": (0.5, 0.85, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, bb_len, bb_k, tick_mult, pos_thresh, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(bb_len, min_periods=bb_len).mean()
    sd = close.rolling(bb_len, min_periods=bb_len).std(ddof=0)
    lower_band = ma - bb_k * sd

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    vol_avg_prev = volume.shift(1).rolling(bb_len, min_periods=bb_len).mean()
    vol_ratio = volume / vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["close_pos"] = close_pos
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    out["pierced_below"] = (low < lower_band).astype(float)
    out["closed_back_inside"] = (close > lower_band).astype(float)

    return out


def generate_signals(df, bb_len, bb_k, tick_mult, pos_thresh, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(bb_len, min_periods=bb_len).mean()
    sd = close.rolling(bb_len, min_periods=bb_len).std(ddof=0)
    lower_band = ma - bb_k * sd

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    vol_avg_prev = volume.shift(1).rolling(bb_len, min_periods=bb_len).mean()

    cond_pierced = low < lower_band
    cond_back_inside = close > lower_band
    cond_pos = close_pos > pos_thresh
    cond_vol = volume > (tick_mult * vol_avg_prev)

    entries = (cond_pierced & cond_back_inside & cond_pos & cond_vol).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    ma_vals = ma.values
    close_vals = close.values
    entries_vals = entries.values

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            mean_revert = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            time_stop = bars_held >= hold_max
            if mean_revert or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue

        if entries_vals[i]:
            in_position = True
            bars_held = 0

    return entries, exits