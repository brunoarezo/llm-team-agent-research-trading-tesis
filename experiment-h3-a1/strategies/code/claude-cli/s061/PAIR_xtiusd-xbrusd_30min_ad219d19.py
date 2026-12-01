import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    std = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, max_hold):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, max_hold)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valid = z.notna()

    # posicion: 0 = plana, 1 = largo spread, -1 = corto spread
    position = 0
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        if not valid.iloc[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_out or bars_in_pos >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_out or bars_in_pos >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto