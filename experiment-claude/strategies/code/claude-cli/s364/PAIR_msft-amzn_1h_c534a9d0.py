import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.0, 1.0, "float"),
    "disp_max_ratio": (1.1, 3.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, disp_max_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / std

    ventana_larga = ventana * 3
    mediana_std = std.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    ratio_disp = std / mediana_std

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["mediana_std"] = mediana_std
    out["ratio_disp"] = ratio_disp

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_z_salida, disp_max_ratio, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_z_salida, disp_max_ratio, hold_max)

    z = ind["z"]
    ratio_disp = ind["ratio_disp"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    disp_vals = ratio_disp.values

    valid = ~np.isnan(z_vals) & ~np.isnan(disp_vals)

    regimen_ok = valid & (disp_vals <= disp_max_ratio)

    señal_larga_cruda = regimen_ok & (z_vals < -umbral_z)
    señal_corta_cruda = regimen_ok & (z_vals > umbral_z)

    estado = 0
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            if estado != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]

        if estado == 1:
            barras_en_posicion += 1
            if (zi >= -umbral_z_salida) or (barras_en_posicion >= hold_max):
                salidas_largo_arr[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if (zi <= umbral_z_salida) or (barras_en_posicion >= hold_max):
                salidas_corto_arr[i] = True
                estado = 0
                barras_en_posicion = 0

        if estado == 0:
            if señal_larga_cruda[i]:
                entradas_largo_arr[i] = True
                estado = 1
                barras_en_posicion = 0
            elif señal_corta_cruda[i]:
                entradas_corto_arr[i] = True
                estado = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto