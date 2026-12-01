import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_win": (30, 200, "int"),
    "z_win": (300, 1500, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, beta_win, z_win, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(beta_win).cov(log_b)
    var_b = log_b.rolling(beta_win).var()
    beta = cov_ab / var_b

    resid = log_a - beta * log_b

    mean_r = resid.rolling(z_win).mean()
    std_r = resid.rolling(z_win).std()
    z = (resid - mean_r) / std_r

    vol_median = df_a["volume"].rolling(50).median()
    activity_expand = df_a["volume"] > vol_median

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["resid"] = resid
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["vol_median"] = vol_median
    out["activity_expand"] = activity_expand

    return out


def generate_signals(df_a, df_b, beta_win, z_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, beta_win, z_win, z_in, z_out, hold_max)
    z = ind["z"]
    activity = ind["activity_expand"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    valid = z.notna() & activity.notna()

    raw_long_entry = valid & (z < -z_in) & activity
    raw_short_entry = valid & (z > z_in) & activity
    raw_exit = valid & (z.abs() < z_out)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    activity_vals = activity.values
    valid_vals = valid.values

    long_entry_arr = np.zeros(n, dtype=bool)
    exit_long_arr = np.zeros(n, dtype=bool)
    short_entry_arr = np.zeros(n, dtype=bool)
    exit_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        act = activity_vals[i]

        if position == 0:
            if zi < -z_in and act:
                position = 1
                bars_in_pos = 0
                long_entry_arr[i] = True
            elif zi > z_in and act:
                position = -1
                bars_in_pos = 0
                short_entry_arr[i] = True
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exit_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exit_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(long_entry_arr, index=df_a.index)
    exits_long = pd.Series(exit_long_arr, index=df_a.index)
    entries_short = pd.Series(short_entry_arr, index=df_a.index)
    exits_short = pd.Series(exit_short_arr, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short