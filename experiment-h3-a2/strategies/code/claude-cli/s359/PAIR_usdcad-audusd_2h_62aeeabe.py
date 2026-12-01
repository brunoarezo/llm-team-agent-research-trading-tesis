import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ratio = log_a - log_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desvio

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["umbral_entrada"] = umbral_z_entrada
    out["umbral_salida"] = umbral_z_salida

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto