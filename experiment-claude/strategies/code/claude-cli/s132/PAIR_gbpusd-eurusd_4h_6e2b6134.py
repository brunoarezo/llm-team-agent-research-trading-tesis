import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (15, 60, "int"),
    "umbral_z": (1.2, 3.0, "float"),
    "salida_z": (0.0, 0.8, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desviacion

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["umbral_largo"] = -umbral_z
    out["umbral_corto"] = umbral_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -salida_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= salida_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto