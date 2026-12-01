import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (10, 80, "int"),
    "z_in": (1.0, 2.5, "float"),
    "z_out": (0.1, 1.2, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _zscore(df_a, df_b, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_ratio = np.log(close_a / close_b)
    mean = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(window=z_len, min_periods=z_len).std()

    z = (log_ratio - mean) / std.replace(0, np.nan)

    return log_ratio, mean, std, z


def indicators(df_a, df_b, z_len, z_in, z_out, z_stop, hold_max):
    log_ratio, mean, std, z = _zscore(df_a, df_b, z_len)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, z_stop, hold_max):
    log_ratio, mean, std, z = _zscore(df_a, df_b, z_len)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if math.isnan(zv):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zv < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zv > -z_out or zv < -z_stop or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zv < z_out or zv > z_stop or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto