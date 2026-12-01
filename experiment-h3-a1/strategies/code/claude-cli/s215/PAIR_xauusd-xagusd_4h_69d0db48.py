import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana_larga": (100, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_larga, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # log-ratio del spread entre los dos metales
    log_ratio = np.log(close_a) - np.log(close_b)

    # media y desviacion sobre una ventana LARGA (absorbe la deriva no estacionaria)
    media_larga = log_ratio.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = log_ratio.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    # z-score de la dislocacion respecto a la media larga, normalizado por volatilidad propia
    z_score = (log_ratio - media_larga) / desv_larga

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, ventana_larga, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, z_entrada, z_salida, hold_max)
    z_vals = ind["z_score"].values

    n = len(z_vals)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # estado interno: 0 = plano, 1 = largo el spread, -1 = corto el spread
    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto