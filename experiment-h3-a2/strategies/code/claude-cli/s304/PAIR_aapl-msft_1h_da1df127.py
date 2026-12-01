import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(lookback).mean().shift(1)
    std = log_ratio.rolling(lookback).std().shift(1)

    z = (log_ratio - mean) / std

    std_median = std.rolling(4 * lookback).median()

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_median"] = std_median

    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max)

    z = ind["z"]
    vol_filter = ind["std"] > ind["std_median"]

    raw_long_entry = (z < -z_entrada) & vol_filter
    raw_short_entry = (z > z_entrada) & vol_filter
    exit_cond = z.abs() < z_salida

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    exit_vals = exit_cond.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if raw_long_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto