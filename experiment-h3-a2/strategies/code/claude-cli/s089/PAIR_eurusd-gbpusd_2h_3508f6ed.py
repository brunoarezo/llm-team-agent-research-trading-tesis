import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "vol_n": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, z_n, vol_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean_spread = spread.rolling(z_n, min_periods=z_n).mean()
    std_spread = spread.rolling(z_n, min_periods=z_n).std()

    z_score = (spread - mean_spread) / std_spread.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    ret_spread = ret_a - ret_b

    realized_vol = ret_spread.rolling(vol_n, min_periods=vol_n).std()
    median_vol = realized_vol.rolling(vol_n, min_periods=vol_n).median()

    vol_ratio = realized_vol / median_vol.replace(0.0, np.nan)
    vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan)

    z_norm = z_score / vol_ratio.replace(0.0, np.nan)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["mean_spread"] = mean_spread
    df["std_spread"] = std_spread
    df["z_score"] = z_score
    df["realized_vol"] = realized_vol
    df["median_vol"] = median_vol
    df["vol_ratio"] = vol_ratio
    df["z_norm"] = z_norm

    return df


def generate_signals(df_a, df_b, z_n, vol_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_n, vol_n, z_entry, z_exit, hold_max)
    z_norm = ind["z_norm"]

    n = len(df_a)
    index = df_a.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    valid = z_norm.notna()

    z_vals = z_norm.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        z = z_vals[i]

        if position == 0:
            if z < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z >= -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short