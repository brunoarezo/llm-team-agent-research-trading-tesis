import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "umbral_entrada": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "contraccion_pct": (0.4, 0.9, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, contraccion_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (log_ratio - media) / desvio.replace(0.0, np.nan)

    # rango verdadero (true range) de cada pata, usando solo datos hasta la barra actual
    prev_close_a = close_a.shift(1)
    tr_a = pd.concat([
        df_a["high"] - df_a["low"],
        (df_a["high"] - prev_close_a).abs(),
        (df_a["low"] - prev_close_a).abs(),
    ], axis=1).max(axis=1)

    prev_close_b = close_b.shift(1)
    tr_b = pd.concat([
        df_b["high"] - df_b["low"],
        (df_b["high"] - prev_close_b).abs(),
        (df_b["low"] - prev_close_b).abs(),
    ], axis=1).max(axis=1)

    rango_medio = (tr_a + tr_b) / 2.0
    rango_suavizado = rango_medio.rolling(window=5, min_periods=5).mean()

    # mediana móvil (solo pasado) del rango suavizado, para detectar contracción
    rango_mediana = rango_suavizado.rolling(window=ventana, min_periods=ventana).median()

    contraccion = rango_suavizado <= (rango_mediana * contraccion_pct)

    df = pd.DataFrame(index=df_a.index)
    df["log_ratio"] = log_ratio
    df["media"] = media
    df["desvio"] = desvio
    df["zscore"] = zscore
    df["rango_suavizado"] = rango_suavizado
    df["rango_mediana"] = rango_mediana
    df["contraccion"] = contraccion

    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, contraccion_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, contraccion_pct, hold_max)
    zscore = ind["zscore"]
    contraccion = ind["contraccion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = zscore.notna() & contraccion.notna()

    z = zscore.values
    c = contraccion.values
    v = valid.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if not v[i]:
            # sin datos válidos: no se puede evaluar señal, se mantiene el estado
            if en_largo or en_corto:
                barras_en_pos += 1
            continue

        zi = z[i]
        ci = c[i]

        if en_largo:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        # sin posición: evaluar entradas (mutuamente excluyentes por construcción if/elif)
        if zi <= -umbral_entrada and ci:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif zi >= umbral_entrada and ci:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto