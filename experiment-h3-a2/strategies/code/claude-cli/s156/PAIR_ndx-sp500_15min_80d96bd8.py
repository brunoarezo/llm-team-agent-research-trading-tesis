import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (30, 150, "int"),
    "lookback": (20, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (2, 20, "int"),
}


def _rolling_beta(y, x, beta_n):
    x_mean = x.rolling(beta_n).mean()
    y_mean = y.rolling(beta_n).mean()
    cov = (x * y).rolling(beta_n).mean() - x_mean * y_mean
    var = (x * x).rolling(beta_n).mean() - x_mean * x_mean
    beta = cov / var.replace(0.0, np.nan)
    return beta


def indicators(df_a, df_b, beta_n, lookback, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    beta = _rolling_beta(log_a, log_b, beta_n)

    resid = log_a - beta * log_b

    resid_mean = resid.rolling(lookback).mean()
    resid_std = resid.rolling(lookback).std()
    z = (resid - resid_mean) / resid_std.replace(0.0, np.nan)

    resid_ret = resid.diff()
    disp = resid_ret.rolling(lookback).std()
    disp_median = disp.rolling(500).median()
    disp_filter = disp > disp_median

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["resid"] = resid
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["z"] = z
    out["disp"] = disp
    out["disp_median"] = disp_median
    out["disp_filter"] = disp_filter
    return out


def generate_signals(df_a, df_b, beta_n, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, beta_n, lookback, entry_z, exit_z, hold_max)
    z = ind["z"]
    disp_ok = ind["disp_filter"].fillna(False)

    valid = z.notna()

    raw_long_entry = valid & disp_ok & (z < -entry_z)
    raw_short_entry = valid & disp_ok & (z > entry_z)
    raw_exit = valid & (z.abs() < exit_z)

    n = len(df_a)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    rl = raw_long_entry.to_numpy()
    rs = raw_short_entry.to_numpy()
    rx = raw_exit.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if rl[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif rs[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if rx[i] or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if rx[i] or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=df_a.index)
    exits_long = pd.Series(exits_long, index=df_a.index)
    entries_short = pd.Series(entries_short, index=df_a.index)
    exits_short = pd.Series(exits_short, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short