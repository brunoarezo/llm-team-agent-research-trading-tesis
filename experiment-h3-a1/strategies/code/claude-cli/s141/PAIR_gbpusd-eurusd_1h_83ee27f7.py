import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lb": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_th": (0.6, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lb, z_entry, z_exit, vol_th, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=lb, min_periods=lb).mean()
    desv = log_ratio.rolling(window=lb, min_periods=lb).std()

    z = (log_ratio - media) / desv

    ventana_larga = int(3 * lb)
    mediana_desv = desv.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    regimen_anclado = desv < (vol_th * mediana_desv)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["regimen_anclado"] = regimen_anclado
    return out


def generate_signals(df_a, df_b, lb, z_entry, z_exit, vol_th, hold_max):
    ind = indicators(df_a, df_b, lb, z_entry, z_exit, vol_th, hold_max)
    z = ind["z"]
    regimen_anclado = ind["regimen_anclado"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    regimen_vals = regimen_anclado.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        anclado = regimen_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if anclado and zi < -z_entry:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif anclado and zi > z_entry:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto