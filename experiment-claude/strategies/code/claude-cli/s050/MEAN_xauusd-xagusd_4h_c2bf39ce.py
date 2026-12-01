import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "drift_max": (0.3, 3.0, "float"),
    "max_bars": (5, 80, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, drift_max, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean_s = spread.rolling(lookback, min_periods=lookback).mean()
    std_s = spread.rolling(lookback, min_periods=lookback).std()

    long_lookback = 3 * lookback
    mean_s_long = spread.rolling(long_lookback, min_periods=long_lookback).mean()

    z = (spread - mean_s) / std_s
    drift = (mean_s - mean_s_long).abs() / std_s

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["mean_s_long"] = mean_s_long
    out["z"] = z
    out["drift"] = drift
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, drift_max, max_bars):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, drift_max, max_bars)

    z = ind["z"]
    drift = ind["drift"]

    valid = z.notna() & drift.notna()

    no_trend_filter = drift < drift_max

    cheap = (z < -entry_z) & no_trend_filter & valid   # spread barato -> largo
    expensive = (z > entry_z) & no_trend_filter & valid  # spread caro -> corto

    entradas_largo = cheap & (~expensive)
    entradas_corto = expensive & (~cheap)

    near_center = z.abs() < exit_z

    index = df_a.index
    n = len(index)

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    near_center_arr = near_center.to_numpy()
    valid_arr = valid.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            exit_cond = (near_center_arr[i] and valid_arr[i]) or (bars_in_pos >= max_bars)
            if exit_cond:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_cond = (near_center_arr[i] and valid_arr[i]) or (bars_in_pos >= max_bars)
            if exit_cond:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if entradas_largo_arr[i]:
                position = 1
                bars_in_pos = 0
            elif entradas_corto_arr[i]:
                position = -1
                bars_in_pos = 0

    entradas_largo_final = entradas_largo & (~pd.Series(entradas_corto_arr, index=index))
    entradas_corto_final = entradas_corto & (~pd.Series(entradas_largo_arr, index=index))

    salidas_largo = pd.Series(salidas_largo_arr, index=index)
    salidas_corto = pd.Series(salidas_corto_arr, index=index)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto