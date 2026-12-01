import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "mom_n": (3, 20, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_stats(df_a, df_b, anchor_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(anchor_n, min_periods=anchor_n).mean()
    std = spread.rolling(anchor_n, min_periods=anchor_n).std()
    z = (spread - mean) / std
    return spread, mean, std, z


def indicators(df_a, df_b, anchor_n, mom_n, entry_z, exit_z, hold_max):
    spread, mean, std, z = _spread_stats(df_a, df_b, anchor_n)
    spread_change = spread - spread.shift(mom_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = mean
    out["desviacion"] = std
    out["z"] = z
    out["momentum"] = spread_change
    return out


def generate_signals(df_a, df_b, anchor_n, mom_n, entry_z, exit_z, hold_max):
    spread, mean, std, z = _spread_stats(df_a, df_b, anchor_n)
    spread_change = spread - spread.shift(mom_n)

    valid = z.notna() & spread_change.notna()

    raw_long_entry = valid & (z < -entry_z) & (spread_change < 0)
    raw_short_entry = valid & (z > entry_z) & (spread_change > 0)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    rle = raw_long_entry.values
    rse = raw_short_entry.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if rle[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif rse[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto