import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "min_amplitud": (0.5, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df_a, df_b, ventana, k_entrada, min_amplitud, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    desviacion = log_ratio - media
    z = desviacion / std

    amplitud_abs = desviacion.abs()
    amplitud_min_requerida = min_amplitud * std

    df = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "std": std,
            "desviacion": desviacion,
            "z": z,
            "amplitud_abs": amplitud_abs,
            "amplitud_min_requerida": amplitud_min_requerida,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, k_entrada, min_amplitud, hold_max):
    ind = indicators(df_a, df_b, ventana, k_entrada, min_amplitud, hold_max)

    z = ind["z"]
    amplitud_abs = ind["amplitud_abs"]
    amplitud_min_requerida = ind["amplitud_min_requerida"]
    valido = z.notna() & amplitud_min_requerida.notna()

    cond_amplitud = amplitud_abs > amplitud_min_requerida

    cond_barato = (z <= -k_entrada) & cond_amplitud & valido
    cond_caro = (z >= k_entrada) & cond_amplitud & valido

    cruce_media = (
        ((z.shift(1) < 0) & (z >= 0)) | ((z.shift(1) > 0) & (z <= 0))
    ) & valido & z.shift(1).notna()

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    posicion = 0  # 0: plana, 1: largo spread, -1: corto spread
    barras_en_posicion = 0

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values
    cruce_media_vals = cruce_media.values

    for i in range(n):
        if posicion == 0:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if cruce_media_vals[i] or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cruce_media_vals[i] or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto