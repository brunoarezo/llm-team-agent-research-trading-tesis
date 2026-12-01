import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_ruptura": (2.5, 5.0, "float"),
    "barras_max": (40, 250, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_ruptura, barras_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruces frescos de entrada (spread barato / caro)
    cruce_barato = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_caro = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    # Condiciones de salida por reversión completada o ruptura estructural
    reversion = z.abs() < umbral_salida
    ruptura = z.abs() > umbral_ruptura

    valid = z.notna() & z_prev.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if reversion.iloc[i] or ruptura.iloc[i] or barras_en_pos >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if reversion.iloc[i] or ruptura.iloc[i] or barras_en_pos >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cruce_barato.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_caro.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto