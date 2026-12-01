import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (40, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 0.8, "float"),
    "asym_mult": (1.1, 2.5, "float"),
    "hold_max": (6, 48, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, asym_mult, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    vol_a = df_a["volume"].reindex(idx)
    vol_b = df_b["volume"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a + log_b

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    zscore = (spread - mean) / std.replace(0, np.nan)

    ret_a = log_a.diff().abs()
    ret_b = log_b.diff().abs()

    move_a = ret_a * vol_a
    move_b = ret_b * vol_b

    activity_a = vol_a
    activity_b = vol_b

    asym_ratio_a_over_b = activity_a / activity_b.replace(0, np.nan)
    asym_ratio_b_over_a = activity_b / activity_a.replace(0, np.nan)

    asym_dislocation = (asym_ratio_a_over_b >= asym_mult) | (asym_ratio_b_over_a >= asym_mult)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["activity_a"] = activity_a
    out["activity_b"] = activity_b
    out["asym_ratio_a_over_b"] = asym_ratio_a_over_b
    out["asym_ratio_b_over_a"] = asym_ratio_b_over_a
    out["asym_dislocation"] = asym_dislocation
    out["move_a"] = move_a
    out["move_b"] = move_b
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, asym_mult, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, asym_mult, hold_max)
    idx = ind.index
    z = ind["zscore"]
    asym = ind["asym_dislocation"].fillna(False)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    asym_vals = asym.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        asymi = asym_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi <= -z_entry and asymi:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry and asymi:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto