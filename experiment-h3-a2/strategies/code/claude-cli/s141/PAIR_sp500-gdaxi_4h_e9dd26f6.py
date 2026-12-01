import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "disp_q": (0.1, 0.6, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, disp_q, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    std = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    zscore = (log_ratio - mean) / std

    disp_threshold = std.rolling(window=z_n, min_periods=z_n).quantile(disp_q)
    disp_ok = std > disp_threshold

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["disp_threshold"] = disp_threshold
    out["disp_ok"] = disp_ok

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, disp_q, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, disp_q, hold_max)
    zscore = ind["zscore"]
    disp_ok = ind["disp_ok"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = zscore.to_numpy()
    disp_vals = disp_ok.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        disp = disp_vals[i]

        if np.isnan(z) or not disp:
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        exits_long_arr[i] = True
                    else:
                        exits_short_arr[i] = True
                    position = 0
                    bars_in_pos = 0
            continue

        if position == 0:
            if z < -z_in:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_in:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z >= -z_out or bars_in_pos >= hold_max:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z <= z_out or bars_in_pos >= hold_max:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long_arr, index=df_a.index)
    exits_long = pd.Series(exits_long_arr, index=df_a.index)
    entries_short = pd.Series(entries_short_arr, index=df_a.index)
    exits_short = pd.Series(exits_short_arr, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short