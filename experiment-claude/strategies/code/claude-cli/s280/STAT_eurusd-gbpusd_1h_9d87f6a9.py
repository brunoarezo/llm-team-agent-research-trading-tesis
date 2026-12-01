import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (6, 72, "int"),
}


def _en_ventana_ny_londres(index):
    horas = index.hour
    return (horas >= 12) & (horas < 16)


def indicators(df_a, df_b, n_media, umbral_z, z_salida, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=n_media, min_periods=n_media).mean()
    std = ratio.rolling(window=n_media, min_periods=n_media).std()
    z = (ratio - media) / std
    en_ventana = _en_ventana_ny_londres(ratio.index)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, n_media, umbral_z, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_media, umbral_z, z_salida, hold_max)
    z = ind["z"]
    en_ventana = ind["en_ventana"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    ventana_vals = en_ventana.to_numpy()

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = ventana_vals[i]

        if np.isnan(zi):
            barras_en_posicion += 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if vi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto