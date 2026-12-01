import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    mean_s = s.rolling(z_n).mean()
    std_s = s.rolling(z_n).std()
    z = (s - mean_s) / std_s

    n_med = z_n
    roll_std_med = std_s.rolling(n_med).median()
    vol_ratio = std_s / roll_std_med

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ratio <= vol_cap

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, vol_cap, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        ok = vol_ok_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if ok and zi < -z_in:
                position = 1
                bars_in_pos = 0
                entries_long_arr[i] = True
            elif ok and zi > z_in:
                position = -1
                bars_in_pos = 0
                entries_short_arr[i] = True
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=z.index)
    exits_long = pd.Series(exits_long_arr, index=z.index)
    entries_short = pd.Series(entries_short_arr, index=z.index)
    exits_short = pd.Series(exits_short_arr, index=z.index)

    return entries_long, exits_long, entries_short, exits_short