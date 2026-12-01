import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (3, 15, "int"),
    "vol_n": (20, 100, "int"),
    "d_entry": (1.0, 3.5, "float"),
    "share": (0.1, 0.6, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_bars, vol_n, d_entry, share, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(n_bars)
    r_b = log_b - log_b.shift(n_bars)

    diff = r_a - r_b
    diff_std = diff.rolling(vol_n).std()
    z = diff / diff_std

    denom_a = r_a.abs().replace(0.0, np.nan)
    share_ratio = r_b.abs() / denom_a

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["diff"] = diff
    out["diff_std"] = diff_std
    out["z"] = z
    out["share_ratio"] = share_ratio
    return out


def generate_signals(df_a, df_b, n_bars, vol_n, d_entry, share, hold_max):
    ind = indicators(df_a, df_b, n_bars, vol_n, d_entry, share, hold_max)

    diff = ind["diff"]
    diff_std = ind["diff_std"]
    share_ratio = ind["share_ratio"]

    cond_long_raw = (diff < -d_entry * diff_std) & (share_ratio < share)
    cond_short_raw = (diff > d_entry * diff_std) & (share_ratio < share)

    cond_long_raw = cond_long_raw.fillna(False)
    cond_short_raw = cond_short_raw.fillna(False)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    cond_long_arr = cond_long_raw.to_numpy()
    cond_short_arr = cond_short_raw.to_numpy()
    diff_arr = diff.to_numpy()
    log_a_arr = log_a.to_numpy()
    log_b_arr = log_b.to_numpy()

    position = 0
    entry_i = -1
    entry_diff = 0.0
    entry_log_a = 0.0
    entry_log_b = 0.0

    for i in range(n):
        if position == 0:
            if cond_long_arr[i]:
                position = 1
                entry_i = i
                entry_diff = diff_arr[i]
                entry_log_a = log_a_arr[i]
                entry_log_b = log_b_arr[i]
                entries_long.iloc[i] = True
            elif cond_short_arr[i]:
                position = -1
                entry_i = i
                entry_diff = diff_arr[i]
                entry_log_a = log_a_arr[i]
                entry_log_b = log_b_arr[i]
                entries_short.iloc[i] = True
        else:
            cum_diff = (log_a_arr[i] - entry_log_a) - (log_b_arr[i] - entry_log_b)
            bars_held = i - entry_i
            target = -0.5 * entry_diff

            if position == 1:
                if cum_diff > target or bars_held >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    entry_i = -1
            else:
                if cum_diff < target or bars_held >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    entry_i = -1

    return entries_long, exits_long, entries_short, exits_short