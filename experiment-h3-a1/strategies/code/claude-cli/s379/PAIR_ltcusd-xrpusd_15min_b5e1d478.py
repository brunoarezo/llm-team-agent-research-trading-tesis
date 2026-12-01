import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    estado = 0  # 0: sin posicion, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            if zi < -umbral_entrada:
                entradas_largo.iat[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iat[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto