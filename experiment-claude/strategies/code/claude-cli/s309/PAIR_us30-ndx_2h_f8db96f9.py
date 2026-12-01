import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "norm_n": (10, 120, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, norm_n, z_n, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(norm_n)
    ret_b = log_b - log_b.shift(norm_n)

    spread = ret_a - ret_b

    spread_mean = spread.rolling(z_n).mean()
    spread_std = spread.rolling(z_n).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, norm_n, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, norm_n, z_n, z_entrada, z_salida, hold_max)
    z = ind["zscore"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            if position == 1:
                bars_in_pos += 1
            elif position == -1:
                bars_in_pos += 1
            continue

        if position == 0:
            if zv <= -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv >= z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zv) <= z_salida or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zv) <= z_salida or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto