import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_win": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _diff_zscore(df_a, df_b, lookback, z_win):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cum_a = ret_a.rolling(lookback).sum()
    cum_b = ret_b.rolling(lookback).sum()

    std_a = ret_a.rolling(lookback).std()
    std_b = ret_b.rolling(lookback).std()

    r_a = cum_a / std_a
    r_b = cum_b / std_b

    d = r_b - r_a

    mean_d = d.rolling(z_win).mean()
    std_d = d.rolling(z_win).std()

    z = (d - mean_d) / std_d

    return r_a, r_b, d, mean_d, std_d, z


def indicators(df_a, df_b, lookback, z_win, entry_z, hold_max):
    r_a, r_b, d, mean_d, std_d, z = _diff_zscore(df_a, df_b, lookback, z_win)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["entry_threshold_pos"] = entry_z
    out["entry_threshold_neg"] = -entry_z

    return out


def generate_signals(df_a, df_b, lookback, z_win, entry_z, hold_max):
    _, _, _, _, _, z = _diff_zscore(df_a, df_b, lookback, z_win)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= 0.0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= 0.0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short