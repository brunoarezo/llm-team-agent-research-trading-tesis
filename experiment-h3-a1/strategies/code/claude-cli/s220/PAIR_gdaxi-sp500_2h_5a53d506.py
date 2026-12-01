import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_retorno": (5, 60, "int"),
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_retorno, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_n_a = log_a - log_a.shift(n_retorno)
    ret_n_b = log_b - log_b.shift(n_retorno)

    d = ret_n_a - ret_n_b

    media_d = d.rolling(window=ventana, min_periods=ventana).mean()
    std_d = d.rolling(window=ventana, min_periods=ventana).std()

    z = (d - media_d) / std_d

    out = pd.DataFrame(index=df_a.index)
    out["ret_n_a"] = ret_n_a
    out["ret_n_b"] = ret_n_b
    out["d"] = d
    out["media_d"] = media_d
    out["std_d"] = std_d
    out["z"] = z

    return out


def generate_signals(df_a, df_b, n_retorno, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_retorno, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            convergio = abs(zi) < umbral_salida
            venc_tiempo = barras_en_pos >= hold_max

            if convergio or venc_tiempo:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto