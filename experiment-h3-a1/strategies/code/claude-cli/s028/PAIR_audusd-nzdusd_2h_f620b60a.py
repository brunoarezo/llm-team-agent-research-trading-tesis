import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv
    return spread, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_z):
    spread, media, desv, zscore = _spread_stats(df_a, df_b, ventana)

    z_out = umbral_z * 0.2
    z_stop = umbral_z * (3.5 / 1.5)

    df = pd.DataFrame(index=df_a.index)
    df["log_a"] = np.log(df_a["close"])
    df["log_b"] = np.log(df_b["close"])
    df["spread"] = spread
    df["media_spread"] = media
    df["desv_spread"] = desv
    df["zscore"] = zscore
    df["umbral_entrada"] = umbral_z
    df["umbral_salida"] = z_out
    df["umbral_stop"] = z_stop
    return df


def generate_signals(df_a, df_b, ventana, umbral_z):
    _, _, _, zscore = _spread_stats(df_a, df_b, ventana)

    z_out = umbral_z * 0.2
    z_stop = umbral_z * (3.5 / 1.5)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    max_barras = ventana // 2  # tiempo máximo en posición, ligado a la ventana

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = zscore.to_numpy()

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            # sin dato válido de z-score: no se opera esta barra
            if posicion == 1:
                salidas_largo.iloc[i] = False
            elif posicion == -1:
                salidas_corto.iloc[i] = False
            continue

        if posicion == 0:
            if z < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir = (z >= -z_out) or (z < -z_stop) or (barras_en_posicion >= max_barras)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = (z <= z_out) or (z > z_stop) or (barras_en_posicion >= max_barras)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto