import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_z(df_a, df_b, n_z):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    std = log_ratio.rolling(window=n_z, min_periods=n_z).std()

    z = (log_ratio - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    return idx, log_ratio, mean, std, z


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    idx, log_ratio, mean, std, z = _spread_z(df_a, df_b, n_z)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    idx, log_ratio, mean, std, z = _spread_z(df_a, df_b, n_z)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto