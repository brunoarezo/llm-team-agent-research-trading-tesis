import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / sigma.replace(0.0, np.nan)
    return spread, media, sigma, zscore


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    spread, media, sigma, zscore = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["zscore"] = zscore
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, ventana)

    z = zscore
    z_prev = zscore.shift(1)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valid = z.notna() & z_prev.notna()

    # cruces frescos de entrada
    cruce_largo = valid & (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruce_corto = valid & (z > umbral_entrada) & (z_prev <= umbral_entrada)

    # condiciones de salida por reversion a la media o por dislocacion extrema
    salida_media = valid & (z.abs() < umbral_salida)
    salida_stop = valid & (z.abs() > umbral_stop)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()
    valid_vals = valid.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        zt = z_vals[i]
        zt_prev = z_prev_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            salir = (abs(zt) < umbral_salida) or (abs(zt) > umbral_stop) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = (abs(zt) < umbral_salida) or (abs(zt) > umbral_stop) or (barras_en_posicion >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        else:
            if (zt < -umbral_entrada) and (zt_prev >= -umbral_entrada):
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif (zt > umbral_entrada) and (zt_prev <= umbral_entrada):
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto