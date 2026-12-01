import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_vol, k_sigma, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    sigma = ret.rolling(window=n_vol, min_periods=n_vol).std().shift(1)
    vol_avg = volume.rolling(window=n_vol, min_periods=n_vol).mean().shift(1)

    threshold = -k_sigma * sigma
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["prev_close"] = close.shift(1)
    return out


def generate_signals(df, n_vol, k_sigma, vol_mult, hold_max):
    close = df["close"]
    ind = indicators(df, n_vol, k_sigma, vol_mult, hold_max)

    ret = ind["ret"]
    threshold = ind["threshold"]
    vol_ratio = ind["vol_ratio"]
    prev_close = ind["prev_close"]

    raw_entry = (ret <= threshold) & (vol_ratio >= vol_mult)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    reversion_level = np.nan

    close_vals = close.values
    prev_close_vals = prev_close.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                level = prev_close_vals[i]
                if not np.isnan(level):
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    reversion_level = level
        else:
            bars_held = i - entry_idx
            hit_reversion = close_vals[i] >= reversion_level
            hit_timeout = bars_held >= hold_max
            if hit_reversion or hit_timeout:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                reversion_level = np.nan

    return entries, exits