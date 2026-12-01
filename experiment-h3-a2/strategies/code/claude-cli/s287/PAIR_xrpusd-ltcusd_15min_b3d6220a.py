import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _compute_zscore(df_a, df_b, z_window):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean().shift(1)
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std().shift(1)
    zscore = (log_ratio - mean) / std
    return log_ratio, mean, std, zscore


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    log_ratio, mean, std, zscore = _compute_zscore(df_a, df_b, z_window)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["rolling_mean"] = mean
    out["rolling_std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    _, _, _, zscore = _compute_zscore(df_a, df_b, z_window)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z > -z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z < z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto