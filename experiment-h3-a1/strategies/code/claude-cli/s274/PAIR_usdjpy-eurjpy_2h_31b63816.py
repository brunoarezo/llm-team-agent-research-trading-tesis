import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "z_stop": (2.0, 5.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, anchor_n, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    mean = ratio.rolling(anchor_n, min_periods=anchor_n).mean()
    std = ratio.rolling(anchor_n, min_periods=anchor_n).std()
    z = (ratio - mean) / std

    std_median = std.rolling(anchor_n, min_periods=anchor_n).median()
    vol_ok = std > std_median

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_median"] = std_median
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, anchor_n, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & vol_ok.notna()

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        vok = vol_ok_vals[i]

        if position == 0:
            if zi < -z_entry and vok:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and vok:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or zi < -z_stop or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or zi > z_stop or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short