import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "k_in": (1.0, 3.0, "float"),
    "k_out": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n_z, k_in, k_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)
    mean = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    std = log_ratio.rolling(window=n_z, min_periods=n_z).std()
    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_z, k_in, k_out, hold_max):
    ind = indicators(df_a, df_b, n_z, k_in, k_out, hold_max)
    zscore = ind["zscore"]
    idx = zscore.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.values

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            if state != 0:
                bars_in_position += 1
            continue

        if state == 0:
            if z < -k_in:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_position = 0
            elif z > k_in:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_position = 0
        elif state == 1:
            bars_in_position += 1
            if z >= -k_out or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_position = 0
        elif state == -1:
            bars_in_position += 1
            if z <= k_out or bars_in_position >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto