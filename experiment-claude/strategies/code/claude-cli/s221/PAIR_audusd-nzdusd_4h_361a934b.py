import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -entry_z:
                estado = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > entry_z:
                estado = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True

        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto