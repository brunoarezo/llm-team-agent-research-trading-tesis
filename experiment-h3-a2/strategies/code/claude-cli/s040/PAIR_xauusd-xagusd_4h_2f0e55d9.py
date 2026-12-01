import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (100, 500, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (20, 200, "int"),
}


def _log_spread(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    norm_a = close_a / close_a.iloc[0]
    norm_b = close_b / close_b.iloc[0]

    log_spread = np.log(norm_a) - np.log(norm_b)
    return log_spread


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    log_spread = _log_spread(df_a, df_b)

    mean = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    std = log_spread.rolling(window=n_z, min_periods=n_z).std()

    z_score = (log_spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["mean"] = mean
    out["std"] = std
    out["z_score"] = z_score
    out["z_in"] = z_in
    out["z_out"] = z_out
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max)
    z = ind["z_score"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            bars_in_position = bars_in_position + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi <= -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi >= z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if zi >= -z_out or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if zi <= z_out or bars_in_position >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto