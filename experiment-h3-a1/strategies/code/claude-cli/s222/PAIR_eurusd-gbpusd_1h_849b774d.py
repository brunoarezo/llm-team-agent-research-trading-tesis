import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana para media/std del z-score y para la mediana de rango
    "umbral_z": (1.0, 3.0, "float"),  # z-score de entrada (dislocacion)
    "z_exit": (0.1, 1.5, "float"),    # z-score de salida (reversion hacia la media)
    "range_mult": (1.0, 3.0, "float"),# multiplo de la mediana de rango exigido en la barra de entrada
    "hold_max": (10, 200, "int"),     # barras maximas en posicion antes de forzar la salida
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, range_mult, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_close_a = np.log(a["close"])
    log_close_b = np.log(b["close"])
    spread = log_close_a - log_close_b

    spread_mean = spread.rolling(ventana).mean()
    spread_std = spread.rolling(ventana).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # rango verdadero del spread en la barra: suma del rango logaritmico
    # de cada pata durante la misma barra (mide cuanto se desplazo el
    # cociente, no solo el cierre, usando solo datos de la propia barra).
    range_a = np.log(a["high"]) - np.log(a["low"])
    range_b = np.log(b["high"]) - np.log(b["low"])
    range_ab = range_a + range_b

    range_median = range_ab.rolling(ventana).median()
    range_ratio = range_ab / range_median.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "range_ab": range_ab,
            "range_median": range_median,
            "range_ratio": range_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, range_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, range_mult, hold_max)
    idx = ind.index

    z = ind["zscore"]
    ratio = ind["range_ratio"]

    baratos = (z < -umbral_z) & (ratio > range_mult)
    caros = (z > umbral_z) & (ratio > range_mult)

    vuelta_desde_abajo = z >= -z_exit
    vuelta_desde_arriba = z <= z_exit

    baratos = baratos.fillna(False).to_numpy()
    caros = caros.fillna(False).to_numpy()
    vuelta_desde_abajo = vuelta_desde_abajo.fillna(False).to_numpy()
    vuelta_desde_arriba = vuelta_desde_arriba.fillna(False).to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if baratos[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo[i] = True
            elif caros[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if vuelta_desde_abajo[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if vuelta_desde_arriba[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto