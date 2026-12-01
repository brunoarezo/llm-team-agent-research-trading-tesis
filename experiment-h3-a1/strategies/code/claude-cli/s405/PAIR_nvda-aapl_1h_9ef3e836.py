import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "acum_bars": (5, 30, "int"),
    "vol_bars": (30, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, acum_bars, vol_bars, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    acum_a = ret_a.rolling(acum_bars).sum()
    acum_b = ret_b.rolling(acum_bars).sum()

    diff = acum_a - acum_b

    vol_a = ret_a.rolling(vol_bars).std()
    vol_b = ret_b.rolling(vol_bars).std()
    vol_joint = np.sqrt(vol_a ** 2 + vol_b ** 2)

    z = diff / vol_joint.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["acum_a"] = acum_a
    out["acum_b"] = acum_b
    out["diff"] = diff
    out["vol_joint"] = vol_joint
    out["z"] = z
    return out


def generate_signals(df_a, df_b, acum_bars, vol_bars, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, acum_bars, vol_bars, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        if np.isnan(zv):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zv < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_entrada:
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