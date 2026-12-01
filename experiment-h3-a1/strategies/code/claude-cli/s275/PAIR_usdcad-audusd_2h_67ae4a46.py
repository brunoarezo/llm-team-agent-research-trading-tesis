import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, anchor_n, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(window=anchor_n, min_periods=anchor_n).mean()
    desv = ratio.rolling(window=anchor_n, min_periods=anchor_n).std()

    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, anchor_n, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_in, z_out, z_stop, hold_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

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
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi <= -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (abs(zi) <= z_out) or (zi <= -z_stop) or (bars_in_pos >= hold_max):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (abs(zi) <= z_out) or (zi >= z_stop) or (bars_in_pos >= hold_max):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto