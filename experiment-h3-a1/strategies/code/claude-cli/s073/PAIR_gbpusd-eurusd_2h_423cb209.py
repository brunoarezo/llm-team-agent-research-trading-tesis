import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_lookback, z_entrada, z_salida, hold_max):
    # df_a = gbpusd, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=n_lookback, min_periods=n_lookback).mean()
    desv = spread.rolling(window=n_lookback, min_periods=n_lookback).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["log_gbpusd"] = log_a
    out["log_eurusd"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, n_lookback, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_lookback, z_entrada, z_salida, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            continue

        if posicion == 0:
            if z <= -z_entrada:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif z >= z_entrada:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if z >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if z <= z_salida or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=zscore.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=zscore.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=zscore.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=zscore.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto