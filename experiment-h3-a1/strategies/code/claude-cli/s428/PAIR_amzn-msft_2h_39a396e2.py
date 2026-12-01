import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rel_len": (4, 30, "int"),
    "lookback": (40, 260, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "max_hold": (6, 40, "int"),
    "stop_z": (3.0, 5.0, "float"),
}


def _zscore(df_a, df_b, rel_len, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    d = (log_a - log_a.shift(rel_len)) - (log_b - log_b.shift(rel_len))

    mean = d.rolling(lookback).mean()
    std = d.rolling(lookback).std()

    z = (d - mean) / std.replace(0, np.nan)
    return d, mean, std, z


def indicators(df_a, df_b, rel_len, lookback, z_entry, max_hold, stop_z):
    d, mean, std, z = _zscore(df_a, df_b, rel_len, lookback)

    out = pd.DataFrame(index=df_a.index)
    out["rel_diff"] = d
    out["rel_mean"] = mean
    out["rel_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, rel_len, lookback, z_entry, max_hold, stop_z):
    _, _, _, z = _zscore(df_a, df_b, rel_len, lookback)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.values
    exit_thresh = 0.25

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            continue

        if position == 0:
            if zv < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (zv >= -exit_thresh) or (bars_in_pos >= max_hold) or (zv < -stop_z):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (zv <= exit_thresh) or (bars_in_pos >= max_hold) or (zv > stop_z):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short