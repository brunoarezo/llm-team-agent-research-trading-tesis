import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(lookback).mean()
    desv = ratio.rolling(lookback).std()
    z = (ratio - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # cruce hacia abajo del umbral negativo (dislocación barata -> largo spread)
    cruce_barato = (z < -z_entry) & ~(z_prev < -z_entry)
    # cruce hacia arriba del umbral positivo (dislocación cara -> corto spread)
    cruce_caro = (z > z_entry) & ~(z_prev > z_entry)

    z_vals = z.values
    cruce_barato_vals = cruce_barato.values
    cruce_caro_vals = cruce_caro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if cruce_barato_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_caro_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto