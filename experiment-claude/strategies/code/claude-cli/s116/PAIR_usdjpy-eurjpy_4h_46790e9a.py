import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _ratio_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv

    return idx, ratio, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx, ratio, media, desv, z = _ratio_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["banda_superior"] = entry_z
    out["banda_inferior"] = -entry_z
    out["banda_salida_superior"] = exit_z
    out["banda_salida_inferior"] = -exit_z

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx, ratio, media, desv, z = _ratio_stats(df_a, df_b, ventana)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif zi > entry_z:
                entradas_corto[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto