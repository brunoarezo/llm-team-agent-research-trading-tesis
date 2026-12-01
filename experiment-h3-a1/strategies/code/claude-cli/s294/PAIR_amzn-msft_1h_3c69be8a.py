import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx_comun = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx_comun, "close"]
    close_b = df_b.loc[idx_comun, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desvio
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx_comun)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    zscore = ind["zscore"]

    idx = df_a.index.union(df_b.index)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_comun = zscore.reindex(idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for fecha in idx:
        z = z_comun.loc[fecha]

        if pd.isna(z):
            continue

        if en_largo:
            barras_en_pos += 1
            if z >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.loc[fecha] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if z <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.loc[fecha] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if z <= -umbral_entrada:
                entradas_largo.loc[fecha] = True
                en_largo = True
                barras_en_pos = 0
            elif z >= umbral_entrada:
                entradas_corto.loc[fecha] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto