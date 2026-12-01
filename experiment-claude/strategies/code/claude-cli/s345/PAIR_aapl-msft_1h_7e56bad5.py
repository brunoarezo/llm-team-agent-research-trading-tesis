import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(window=lookback, min_periods=lookback).std()

    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    in_long = False
    in_short = False
    bars_held = 0

    z_vals = zscore.to_numpy()

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            if in_long:
                bars_held += 1
            elif in_short:
                bars_held += 1
            continue

        if in_long:
            bars_held += 1
            if abs(z) <= z_exit or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                in_long = False
                bars_held = 0
        elif in_short:
            bars_held += 1
            if abs(z) <= z_exit or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                in_short = False
                bars_held = 0
        else:
            if z <= -z_entry:
                entradas_largo.iloc[i] = True
                in_long = True
                bars_held = 0
            elif z >= z_entry:
                entradas_corto.iloc[i] = True
                in_short = True
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto