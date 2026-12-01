import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_larga_mult": (2, 8, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada, umbral_z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # s_t = log(eurusd) + log(usdchf) -> aprox log(eurchf), ancla por intervencion SNB
    s = log_a + log_b

    media_corta = s.rolling(ventana, min_periods=ventana).mean()
    desv_corta = s.rolling(ventana, min_periods=ventana).std()

    ventana_larga = ventana * ventana_larga_mult
    media_larga = s.rolling(ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = s.rolling(ventana_larga, min_periods=ventana_larga).std()

    z = (s - media_corta) / desv_corta

    # filtro de no-deriva: distancia entre ancla corta y ancla larga, en desv. de la larga
    deriva = (media_corta - media_larga) / desv_larga

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media_corta"] = media_corta
    out["desv_corta"] = desv_corta
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["deriva"] = deriva

    return out


def generate_signals(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_larga_mult, umbral_z_entrada, umbral_z_salida, hold_max)

    z = ind["z"]
    deriva = ind["deriva"]

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # k fijo para el filtro de no-deriva (ancla corta dentro de ±k desv de la ancla larga)
    k_deriva = 1.5

    valid = z.notna() & deriva.notna()
    filtro_deriva = deriva.abs() <= k_deriva

    cond_barato = valid & filtro_deriva & (z <= -umbral_z_entrada)
    cond_caro = valid & filtro_deriva & (z >= umbral_z_entrada)
    cond_reversion = valid & (z.abs() <= umbral_z_salida)

    posicion = 0  # 0 = fuera, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values
    cond_reversion_vals = cond_reversion.values
    valid_vals = valid.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if cond_reversion_vals[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_reversion_vals[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        else:
            if cond_barato_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto