import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 120, "int"),
}


def _zscore(df_a, df_b, ventana):
    ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv
    return ratio, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ratio, media, desv, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if state != 0 else 0
            continue

        if state == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto