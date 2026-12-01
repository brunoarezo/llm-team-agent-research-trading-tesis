import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (30, 600, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 0.75, "float"),
    "hold_max": (6, 150, "int"),
}


def _compute_z(df_a, df_b, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=z_window, min_periods=z_window).mean().shift(1)
    desv = spread.rolling(window=z_window, min_periods=z_window).std().shift(1)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desv, z, idx


def indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max):
    spread, media, desv, z, idx = _compute_z(df_a, df_b, z_window)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, hold_max):
    spread, media, desv, z, idx = _compute_z(df_a, df_b, z_window)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -z_entrada:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif zi >= z_entrada:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto