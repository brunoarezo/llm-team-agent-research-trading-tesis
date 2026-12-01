import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "corr_min": (0.2, 0.8, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_z, z_entry, z_exit, corr_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    mean_r = r.rolling(n_z, min_periods=n_z).mean()
    std_r = r.rolling(n_z, min_periods=n_z).std()
    z = (r - mean_r) / std_r

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    corr = ret_a.rolling(n_z, min_periods=n_z).corr(ret_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = r
    out["mean_spread"] = mean_r
    out["std_spread"] = std_r
    out["z"] = z
    out["corr"] = corr
    return out


def generate_signals(df_a, df_b, n_z, z_entry, z_exit, corr_min, hold_max):
    ind = indicators(df_a, df_b, n_z, z_entry, z_exit, corr_min, hold_max)
    z = ind["z"]
    corr = ind["corr"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & corr.notna()
    coherent = corr > corr_min

    long_entry_cond = valid & coherent & (z < -z_entry)
    short_entry_cond = valid & coherent & (z > z_entry)
    exit_cond_z = valid & (z.abs() < z_exit)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    long_entry_vals = long_entry_cond.to_numpy()
    short_entry_vals = short_entry_cond.to_numpy()
    exit_z_vals = exit_cond_z.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_entry_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_z_vals[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_z_vals[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short