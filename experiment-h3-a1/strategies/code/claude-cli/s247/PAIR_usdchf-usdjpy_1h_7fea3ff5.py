import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "hold_max": (5, 80, "int"),
    "vol_win": (2, 10, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(ventana).mean()
    std_a = log_a.rolling(ventana).std()
    mean_b = log_b.rolling(ventana).mean()
    std_b = log_b.rolling(ventana).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    spread_z = z_a - z_b

    vol_a = df_a["volume"].rolling(vol_win).mean()
    vol_b = df_b["volume"].rolling(vol_win).mean()
    vol_a_ref = df_a["volume"].rolling(ventana).mean()
    vol_b_ref = df_b["volume"].rolling(ventana).mean()

    contraction = (vol_a < vol_a_ref) & (vol_b < vol_b_ref)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_z"] = spread_z
    out["vol_a_short"] = vol_a
    out["vol_b_short"] = vol_b
    out["vol_a_ref"] = vol_a_ref
    out["vol_b_ref"] = vol_b_ref
    out["contraction"] = contraction
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_win):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_win)
    spread_z = ind["spread_z"]
    contraction = ind["contraction"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = spread_z.values
    c_vals = contraction.values
    valid = ~np.isnan(z_vals)

    for i in range(n):
        if not valid[i]:
            continue

        z = z_vals[i]
        c = bool(c_vals[i]) if not math.isnan(c_vals[i]) else False

        if position == 0:
            if z < -z_in and c:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_in and c:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z > -z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto