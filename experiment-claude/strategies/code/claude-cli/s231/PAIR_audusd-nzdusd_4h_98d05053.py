import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (5, 60, "int"),
    "n_vol": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, n_ret, n_vol, z_entrada, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(n_ret)
    ret_b = log_b - log_b.shift(n_ret)

    d = ret_a - ret_b
    d_std = d.rolling(window=n_vol, min_periods=n_vol).std(ddof=0)

    z = d / d_std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_std"] = d_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ret, n_vol, z_entrada, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_vol, z_entrada, hold_max)
    d = ind["d"]
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    d_vals = d.values
    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        d_i = d_vals[i]
        z_i = z_vals[i]

        if position == 0:
            if z_i < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z_i > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if d_i >= 0 or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if d_i <= 0 or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto