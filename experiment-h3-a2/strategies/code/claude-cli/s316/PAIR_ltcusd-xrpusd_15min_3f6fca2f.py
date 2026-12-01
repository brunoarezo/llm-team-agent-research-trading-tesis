import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, vol_cap, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    ret = spread.diff()
    realized_vol = ret.rolling(window=z_n, min_periods=z_n).std()
    vol_median = realized_vol.expanding(min_periods=z_n).median()
    vol_ratio = realized_vol / vol_median.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, vol_cap, hold_max)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    valid = zscore.notna() & vol_ratio.notna()
    vol_ok = vol_ratio <= vol_cap

    raw_long_entry = valid & vol_ok & (zscore < -z_entry)
    raw_short_entry = valid & vol_ok & (zscore > z_entry)
    exit_zone = valid & (zscore.abs() <= z_exit)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_entry_vals = raw_long_entry.values
    raw_short_entry_vals = raw_short_entry.values
    exit_zone_vals = exit_zone.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_entry_vals[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif raw_short_entry_vals[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_zone_vals[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_zone_vals[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short