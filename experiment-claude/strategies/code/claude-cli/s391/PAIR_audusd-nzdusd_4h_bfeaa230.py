import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "entrada_z": (1.5, 3.5, "float"),
    "salida_z": (0.0, 1.0, "float"),
    "ruptura_z": (3.5, 6.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _zscore(df_a, df_b, ventana):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, ventana, entrada_z, salida_z, ruptura_z, hold_max):
    s, media, desv, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, ruptura_z, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            posicion = 0
            barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -entrada_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entrada_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < salida_z or zi < -ruptura_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < salida_z or zi > ruptura_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto