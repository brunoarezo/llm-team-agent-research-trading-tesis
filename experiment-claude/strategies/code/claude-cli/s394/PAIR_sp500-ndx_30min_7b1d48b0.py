import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_acum": (3, 30, "int"),
    "ventana_vol": (40, 300, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df_a, df_b, ventana_acum, ventana_vol, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    d = log_ret_a - log_ret_b

    R = d.rolling(window=ventana_acum, min_periods=ventana_acum).sum()

    v = R.rolling(window=ventana_vol, min_periods=ventana_vol).std().shift(1)

    z = R / v

    out = pd.DataFrame(index=df_a.index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["d"] = d
    out["R"] = R
    out["v"] = v
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana_acum, ventana_vol, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana_acum, ventana_vol, umbral_z, hold_max)
    z = ind["z"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > 0 or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < 0 or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto