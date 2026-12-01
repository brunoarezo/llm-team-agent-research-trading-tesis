import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    mean = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    std = log_spread.rolling(window=n_z, min_periods=n_z).std()
    zscore = (log_spread - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position == 1:
                salidas_largo.iloc[i] = True
            elif position == -1:
                salidas_corto.iloc[i] = True
            position = 0
            bars_in_pos = 0
            continue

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
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto