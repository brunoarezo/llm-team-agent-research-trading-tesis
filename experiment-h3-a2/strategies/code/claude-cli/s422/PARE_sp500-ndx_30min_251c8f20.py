import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_bars": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "z_stop": (3.0, 7.0, "float"),
    "max_disp": (1.2, 4.0, "float"),
}


def _zscore(df_a, df_b, ma_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    r = r.reindex(df_a.index)

    mean_prev = r.rolling(window=ma_bars, min_periods=ma_bars).mean().shift(1)
    std_prev = r.rolling(window=ma_bars, min_periods=ma_bars).std().shift(1)

    z = (r - mean_prev) / std_prev

    disp_median = std_prev.rolling(window=4 * ma_bars, min_periods=4 * ma_bars).median()

    return r, mean_prev, std_prev, z, disp_median


def indicators(df_a, df_b, ma_bars, z_entry, z_exit, z_stop, max_disp):
    r, mean_prev, std_prev, z, disp_median = _zscore(df_a, df_b, ma_bars)

    anchor_ok = std_prev <= (max_disp * disp_median)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["mean_prev"] = mean_prev
    out["std_prev"] = std_prev
    out["zscore"] = z
    out["disp_median"] = disp_median
    out["anchor_ok"] = anchor_ok
    return out


def generate_signals(df_a, df_b, ma_bars, z_entry, z_exit, z_stop, max_disp):
    ind = indicators(df_a, df_b, ma_bars, z_entry, z_exit, z_stop, max_disp)
    z = ind["zscore"]
    anchor_ok = ind["anchor_ok"].fillna(False)

    valid = z.notna()

    entries_long = valid & anchor_ok & (z <= -z_entry)
    entries_short = valid & anchor_ok & (z >= z_entry)

    exits_long = valid & ((z >= -z_exit) | (z <= -z_stop))
    exits_short = valid & ((z <= z_exit) | (z >= z_stop))

    entries_long = entries_long & ~entries_short
    entries_short = entries_short & ~entries_long

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_long = exits_long.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short