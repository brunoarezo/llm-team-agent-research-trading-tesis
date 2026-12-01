import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "k_barras": (2, 15, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_barras, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (r - media) / desv.replace(0, np.nan)

    ret_k_a = log_a - log_a.shift(k_barras)
    ret_k_b = log_b - log_b.shift(k_barras)

    abs_ret_a = ret_k_a.abs()
    abs_ret_b = ret_k_b.abs()

    asimetria_a = abs_ret_a > 2.0 * abs_ret_b
    asimetria_b = abs_ret_b > 2.0 * abs_ret_a
    dislocacion_asimetrica = asimetria_a | asimetria_b

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media_r"] = media
    out["desv_r"] = desv
    out["z"] = z
    out["ret_k_a"] = ret_k_a
    out["ret_k_b"] = ret_k_b
    out["abs_ret_a"] = abs_ret_a
    out["abs_ret_b"] = abs_ret_b
    out["dislocacion_asimetrica"] = dislocacion_asimetrica

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_barras, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, k_barras, hold_max)
    z = ind["z"]
    dislocacion = ind["dislocacion_asimetrica"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & dislocacion.notna()

    señal_largo_bruta = valido & (z < -umbral_z) & dislocacion
    señal_corto_bruta = valido & (z > umbral_z) & dislocacion

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    largo_bruto_vals = señal_largo_bruta.values
    corto_bruto_vals = señal_corto_bruta.values
    valido_vals = valido.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida_z or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida_z or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if largo_bruto_vals[i] and not corto_bruto_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif corto_bruto_vals[i] and not largo_bruto_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto