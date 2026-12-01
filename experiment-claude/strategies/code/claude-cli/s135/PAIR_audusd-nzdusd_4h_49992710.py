import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (60, 220, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "min_disp": (0.0005, 0.01, "float"),
    "max_hold": (10, 90, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, min_disp, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    log_ratio = log_ratio.reindex(df_a.index)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    mean_closed = mean.shift(1)
    std_closed = std.shift(1)

    zscore = (log_ratio - mean_closed) / std_closed
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean_closed
    out["std"] = std_closed
    out["zscore"] = zscore
    out["disp_ok"] = std_closed > min_disp

    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, min_disp, max_hold):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, min_disp, max_hold)
    zscore = ind["zscore"]
    disp_ok = ind["disp_ok"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = zscore.to_numpy()
    disp_vals = disp_ok.to_numpy()

    for i in range(n):
        z = z_vals[i]
        disp = disp_vals[i]

        if np.isnan(z):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if disp and z < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif disp and z > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z >= -z_exit or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z <= z_exit or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short