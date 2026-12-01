import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 240, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 0.8, "float"),
    "hold_max": (5, 40, "int"),
    "z_stop": (3.0, 6.0, "float"),
}


def _compute_z(df_a, df_b, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx].sort_index()
    close_b = close_b.loc[idx].sort_index()

    r = np.log(close_a) - np.log(close_b)
    mean_r = r.rolling(window=z_len, min_periods=z_len).mean()
    std_r = r.rolling(window=z_len, min_periods=z_len).std()

    z = (r - mean_r) / std_r.replace(0.0, np.nan)

    return r, mean_r, std_r, z


def indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max, z_stop):
    r, mean_r, std_r, z = _compute_z(df_a, df_b, z_len)

    out = pd.DataFrame(index=r.index)
    out["log_ratio"] = r
    out["mean_ratio"] = mean_r
    out["std_ratio"] = std_r
    out["zscore"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["z_stop"] = z_stop

    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, hold_max, z_stop):
    r, mean_r, std_r, z = _compute_z(df_a, df_b, z_len)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.values

    state = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if state != 0:
                bars_in_pos += 1
            continue

        if state == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            should_exit = (abs(zi) < z_exit) or (bars_in_pos >= hold_max) or (abs(zi) > z_stop)
            if should_exit:
                exits_long.iloc[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            should_exit = (abs(zi) < z_exit) or (bars_in_pos >= hold_max) or (abs(zi) > z_stop)
            if should_exit:
                exits_short.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short