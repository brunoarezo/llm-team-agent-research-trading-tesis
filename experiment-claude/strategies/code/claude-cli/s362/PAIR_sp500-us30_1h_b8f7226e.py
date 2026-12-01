import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_z_entrada"] = umbral_z_entrada
    out["umbral_z_salida"] = umbral_z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -umbral_z_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= umbral_z_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= umbral_z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto