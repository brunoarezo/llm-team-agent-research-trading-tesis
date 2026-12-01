import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_prev = z.shift(1)

    cruza_abajo_entrada = (z_prev >= -umbral_entrada) & (z < -umbral_entrada)
    cruza_arriba_entrada = (z_prev <= umbral_entrada) & (z > umbral_entrada)

    z_vals = z.values
    cruza_abajo_entrada_v = cruza_abajo_entrada.values
    cruza_arriba_entrada_v = cruza_arriba_entrada.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_v = np.zeros(n, dtype=bool)
    salidas_largo_v = np.zeros(n, dtype=bool)
    entradas_corto_v = np.zeros(n, dtype=bool)
    salidas_corto_v = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if cruza_abajo_entrada_v[i]:
                entradas_largo_v[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruza_arriba_entrada_v[i]:
                entradas_corto_v[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida:
                salidas_largo_v[i] = True
                posicion = 0
                barras_en_pos = 0
            elif zi < -umbral_stop:
                salidas_largo_v[i] = True
                posicion = 0
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_largo_v[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida:
                salidas_corto_v[i] = True
                posicion = 0
                barras_en_pos = 0
            elif zi > umbral_stop:
                salidas_corto_v[i] = True
                posicion = 0
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_corto_v[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_v, index=z.index)
    salidas_largo = pd.Series(salidas_largo_v, index=z.index)
    entradas_corto = pd.Series(entradas_corto_v, index=z.index)
    salidas_corto = pd.Series(salidas_corto_v, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto