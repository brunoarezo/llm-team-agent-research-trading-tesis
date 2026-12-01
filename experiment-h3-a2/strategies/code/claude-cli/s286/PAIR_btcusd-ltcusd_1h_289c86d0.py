import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = ratio.rolling(window=ventana_z, min_periods=ventana_z).std()
    z = (ratio - media) / desv

    desv_mediana = desv.rolling(window=200, min_periods=200).median()
    dispersion_alta = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["dispersion_alta"] = dispersion_alta

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    dispersion_alta = ind["dispersion_alta"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & dispersion_alta.notna()

    largo_cruda = valid & dispersion_alta & (z >= umbral_z)
    corto_cruda = valid & dispersion_alta & (z <= -umbral_z)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    largo_vals = largo_cruda.to_numpy()
    corto_vals = corto_cruda.to_numpy()
    valid_vals = valid.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            if (abs(zi) <= umbral_salida) or (barras_en_pos >= hold_max):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (abs(zi) <= umbral_salida) or (barras_en_pos >= hold_max):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if largo_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif corto_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto