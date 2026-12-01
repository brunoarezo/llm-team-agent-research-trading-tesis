import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "ventana_disp": (2, 8, "int"),
    "max_barras": (5, 200, "int"),
}


def _zscore_log_ratio(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / sigma
    return log_ratio, media, sigma, zscore


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_disp, max_barras):
    log_ratio, media, sigma, zscore = _zscore_log_ratio(df_a, df_b, ventana)

    # Mediana histórica de la dispersión (sigma) sobre las últimas ventana_disp*ventana barras,
    # usando solo información pasada (shift(1) evita incluir la barra actual en su propia referencia
    # histórica, aunque sigma ya es causal; se mantiene la ventana centrada en el pasado).
    ventana_larga = ventana_disp * ventana
    sigma_mediana_larga = sigma.rolling(window=ventana_larga, min_periods=ventana_larga).median()

    dispersion_real = sigma > sigma_mediana_larga

    df = pd.DataFrame(index=df_a.index)
    df["log_ratio"] = log_ratio
    df["media"] = media
    df["sigma"] = sigma
    df["zscore"] = zscore
    df["sigma_mediana_larga"] = sigma_mediana_larga
    df["dispersion_real"] = dispersion_real
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_disp, max_barras):
    df = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_disp, max_barras)
    zscore = df["zscore"]
    dispersion_real = df["dispersion_real"].fillna(False)

    valido = zscore.notna() & df["sigma_mediana_larga"].notna()

    barato = valido & dispersion_real & (zscore < -umbral_z)
    caro = valido & dispersion_real & (zscore > umbral_z)

    entradas_largo = barato
    entradas_corto = caro

    # Salidas por reversión del z-score hacia la banda de salida (simétrica en ambas direcciones)
    salida_largo_z = valido & (zscore > -umbral_salida)
    salida_corto_z = valido & (zscore < umbral_salida)

    n = len(df)
    salidas_largo = pd.Series(False, index=df.index)
    salidas_corto = pd.Series(False, index=df.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_final = pd.Series(False, index=df.index)
    entradas_corto_final = pd.Series(False, index=df.index)

    idx = df.index
    for i in range(n):
        quiere_largo = bool(entradas_largo.iloc[i])
        quiere_corto = bool(entradas_corto.iloc[i])

        if en_largo:
            barras_en_pos += 1
            salir = bool(salida_largo_z.iloc[i]) or (barras_en_pos >= max_barras)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = bool(salida_corto_z.iloc[i]) or (barras_en_pos >= max_barras)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if quiere_largo and not quiere_corto:
                entradas_largo_final.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif quiere_corto and not quiere_largo:
                entradas_corto_final.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto