import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_n": (3, 12, "int"),
    "drop_mult": (1.5, 4.0, "float"),
    "target": (0.01, 0.08, "float"),
    "hold_max": (5, 60, "int"),
    "vol_window": (30, 80, "int"),
}


def indicators(df, drop_n, drop_mult, target, hold_max, vol_window):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    cum_drop = close.pct_change(drop_n)

    ret_std_dn = ret.rolling(drop_n).std()
    drop_threshold_std = ret_std_dn.rolling(200, min_periods=20).std()

    vol_median = volume.rolling(vol_window, min_periods=10).median()
    vol_p80 = volume.rolling(vol_window, min_periods=10).quantile(0.8)

    exhausted_recent_high = (volume >= vol_p80).rolling(drop_n).max().astype(bool)

    low_min_dn = df["low"].rolling(drop_n).min()

    out = pd.DataFrame(index=df.index)
    out["cum_drop"] = cum_drop
    out["drop_threshold_std"] = drop_threshold_std
    out["vol_median"] = vol_median
    out["vol_p80"] = vol_p80
    out["exhausted_recent_high"] = exhausted_recent_high.astype(float)
    out["low_min_dn"] = low_min_dn
    out["volume"] = volume

    return out


def generate_signals(df, drop_n, drop_mult, target, hold_max, vol_window):
    close = df["close"]
    ind = indicators(df, drop_n, drop_mult, target, hold_max, vol_window)

    drop_cond = ind["cum_drop"] <= -drop_mult * ind["drop_threshold_std"]
    exhaustion_cond = (ind["volume"] < ind["vol_median"]) & (ind["exhausted_recent_high"] > 0)

    raw_entry = (drop_cond & exhaustion_cond).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    stop_level = np.nan

    close_vals = close.values
    low_min_vals = ind["low_min_dn"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
                stop_level = low_min_vals[i]
        else:
            bars_held = i - entry_idx
            target_hit = close_vals[i] >= entry_price * (1.0 + target)
            stop_hit = (not math.isnan(stop_level)) and (close_vals[i] <= stop_level)
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                stop_level = np.nan

    return entries, exits