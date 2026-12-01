import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _synthetic_spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b
    return s, log_a, log_b


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    s, log_a, log_b = _synthetic_spread(df_a, df_b)

    mean = s.rolling(window=z_window, min_periods=z_window).mean()
    std = s.rolling(window=z_window, min_periods=z_window).std()
    z = (s - mean) / std

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    coherent = (np.sign(ret_a) == np.sign(ret_b)) & (ret_a != 0) & (ret_b != 0)

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["coherent"] = coherent
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max)
    z = ind["z"]
    coherent = ind["coherent"]

    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    coh_vals = coherent.to_numpy()

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        coh_i = coh_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry and coh_i:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and coh_i:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short