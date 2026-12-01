import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (12, 240, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    z_prev_vals = z_prev.values

    for i in range(n):
        zi = z_vals[i]
        zpi = z_prev_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            cruzo_abajo = (not np.isnan(zpi)) and (zpi > -umbral_entrada) and (zi <= -umbral_entrada)
            cruzo_arriba = (not np.isnan(zpi)) and (zpi < umbral_entrada) and (zi >= umbral_entrada)

            if cruzo_abajo:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruzo_arriba:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1

            if posicion == 1:
                salir = (abs(zi) <= umbral_salida) or (barras_en_pos >= hold_max) or (zi <= -umbral_stop)
                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                salir = (abs(zi) <= umbral_salida) or (barras_en_pos >= hold_max) or (zi >= umbral_stop)
                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto