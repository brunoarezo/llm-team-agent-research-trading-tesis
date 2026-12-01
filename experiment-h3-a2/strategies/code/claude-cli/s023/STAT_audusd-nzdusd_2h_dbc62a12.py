import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 100, "int"),
    "umbral_entrada": (0.8, 2.4, "float"),
    "umbral_salida": (0.05, 0.5, "float"),
    "max_barras": (10, 50, "int"),
}


def _zscore_spread(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion
    return spread, media, desviacion, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    spread, media, desviacion, z = _zscore_spread(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["z_score"] = z
    out["banda_entrada_larga"] = -umbral_entrada
    out["banda_entrada_corta"] = umbral_entrada
    out["banda_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    _, _, _, z = _zscore_spread(df_a, df_b, ventana)

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= max_barras:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )