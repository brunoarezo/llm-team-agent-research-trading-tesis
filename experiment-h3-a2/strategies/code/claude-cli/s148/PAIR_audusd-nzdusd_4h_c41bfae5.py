import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "min_amplitud_pct": (0.005, 0.05, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_amplitud_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv.replace(0, np.nan)

    roll_max = ratio.rolling(window=ventana, min_periods=ventana).max()
    roll_min = ratio.rolling(window=ventana, min_periods=ventana).min()
    amplitud = roll_max - roll_min

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["amplitud"] = amplitud
    out["min_amplitud"] = min_amplitud_pct
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, min_amplitud_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_amplitud_pct, hold_max)

    z = ind["z"]
    amplitud = ind["amplitud"]

    filtro_amplitud = amplitud >= min_amplitud_pct

    barato = (z <= -umbral_z) & filtro_amplitud
    caro = (z >= umbral_z) & filtro_amplitud

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_valores = z.to_numpy()
    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo, -1 corto
    barras_en_posicion = 0

    for i in range(n):
        zi = z_valores[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if barato_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto