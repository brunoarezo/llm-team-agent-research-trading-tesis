import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_n": (3, 30, "int"),
    "std_n": (20, 150, "int"),
    "k": (1.0, 3.5, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df_a, df_b, ventana_n, std_n, k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(ventana_n)
    ret_b = log_b - log_b.shift(ventana_n)

    div = ret_a - ret_b
    div_std = div.rolling(std_n).std()
    div_norm = div / div_std.replace(0, np.nan)

    dominancia_a = ret_a.abs() > ret_b.abs()

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["div"] = div
    out["div_std"] = div_std
    out["div_norm"] = div_norm
    out["dominancia_a"] = dominancia_a
    return out


def generate_signals(df_a, df_b, ventana_n, std_n, k, hold_max):
    ind = indicators(df_a, df_b, ventana_n, std_n, k, hold_max)
    div_norm = ind["div_norm"]
    dominancia_a = ind["dominancia_a"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = div_norm.notna()

    cond_largo = valid & (div_norm < -k) & dominancia_a
    cond_corto = valid & (div_norm > k) & dominancia_a

    div_arr = div_norm.to_numpy()
    cond_largo_arr = cond_largo.to_numpy()
    cond_corto_arr = cond_corto.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        d = div_arr[i]

        if posicion == 1:
            barras_en_pos += 1
            cruce_cero = (not np.isnan(d)) and d >= 0
            expirado = barras_en_pos >= hold_max
            if cruce_cero or expirado:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruce_cero = (not np.isnan(d)) and d <= 0
            expirado = barras_en_pos >= hold_max
            if cruce_cero or expirado:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_largo_arr[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_arr[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto