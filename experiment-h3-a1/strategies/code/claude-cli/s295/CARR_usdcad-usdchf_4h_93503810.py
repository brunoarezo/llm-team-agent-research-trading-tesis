import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).reindex(close_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z_score = (spread - media) / desvio.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z_score"] = z_score
    out["umbral_entrada_bajo"] = -z_entrada
    out["umbral_medio_bajo"] = -z_entrada / 2.0
    out["umbral_salida_bajo"] = -z_salida

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z_score"]
    idx = z.index
    n = len(idx)

    z_prev = z.shift(1)

    umbral_bajo = -z_entrada
    umbral_medio_bajo = -z_entrada / 2.0
    umbral_salida_bajo = -z_salida

    cond_entrada_largo = (z < umbral_bajo) & (z_prev < umbral_medio_bajo)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    cond_entrada_vals = cond_entrada_largo.to_numpy()

    en_posicion = False
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = z_vals[i]
        if np.isnan(z_i):
            if en_posicion:
                barras_en_pos += 1
            continue

        if en_posicion:
            barras_en_pos += 1
            salir = (z_i > umbral_salida_bajo) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if cond_entrada_vals[i]:
                entradas_largo_arr[i] = True
                en_posicion = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    # No se opera el lado corto del spread: la estrategia solo explota
    # la depresión de la pata de alto tipo (CAD) comprando el spread.
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto