import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "vol_ratio_max": (1.2, 3.0, "float"),
}


def indicators(df_a, df_b, n, z_entry, z_exit, hold_max, vol_ratio_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    mean_s = s.rolling(window=n, min_periods=n).mean()
    std_s = s.rolling(window=n, min_periods=n).std()
    z = (s - mean_s) / std_s

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    vol_a = ret_a.rolling(window=n, min_periods=n).std()
    vol_b = ret_b.rolling(window=n, min_periods=n).std()
    vol_ratio = vol_a / vol_b
    vol_ok = (vol_ratio <= vol_ratio_max) & (vol_ratio >= 1.0 / vol_ratio_max)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok
    out["z_entry_level"] = z_entry
    out["z_exit_level"] = z_exit
    out["hold_max_level"] = hold_max
    return out


def generate_signals(df_a, df_b, n, z_entry, z_exit, hold_max, vol_ratio_max):
    ind = indicators(df_a, df_b, n, z_entry, z_exit, hold_max, vol_ratio_max)
    idx = df_a.index
    length = len(idx)

    z_vals = ind["z"].to_numpy()
    vol_ok_vals = ind["vol_ok"].to_numpy()

    entries_long = np.zeros(length, dtype=bool)
    exits_long = np.zeros(length, dtype=bool)
    entries_short = np.zeros(length, dtype=bool)
    exits_short = np.zeros(length, dtype=bool)

    z_stop = z_entry * 2.5

    state = 0
    bars_in_pos = 0

    for i in range(length):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        oki = bool(vol_ok_vals[i])

        long_cond = (zi < -z_entry) and oki
        short_cond = (zi > z_entry) and oki

        if state == 1:
            bars_in_pos += 1
            exit_cond = (abs(zi) < z_exit) or (bars_in_pos >= hold_max) or (abs(zi) > z_stop)
            if short_cond:
                exits_long[i] = True
                entries_short[i] = True
                state = -1
                bars_in_pos = 0
            elif exit_cond:
                exits_long[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            exit_cond = (abs(zi) < z_exit) or (bars_in_pos >= hold_max) or (abs(zi) > z_stop)
            if long_cond:
                exits_short[i] = True
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif exit_cond:
                exits_short[i] = True
                state = 0
                bars_in_pos = 0
        else:
            if long_cond:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif short_cond:
                entries_short[i] = True
                state = -1
                bars_in_pos = 0

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s