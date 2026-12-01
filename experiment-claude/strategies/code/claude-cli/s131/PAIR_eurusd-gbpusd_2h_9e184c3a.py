import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 180, "int"),
    "umbral_entrada": (1.2, 3.2, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) <= umbral_salida or barras_en_pos >= max_barras:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) <= umbral_salida or barras_en_pos >= max_barras:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto