import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_div": (0.3, 2.0, "float"),
    "banda_salida": (0.1, 0.8, "float"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_div, banda_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(ventana_z, min_periods=ventana_z).std()
    zscore = (log_ratio - media) / desv

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    media_vol_a = vol_a.rolling(ventana_z, min_periods=ventana_z).mean()
    media_vol_b = vol_b.rolling(ventana_z, min_periods=ventana_z).mean()

    ratio_vol_a = vol_a / media_vol_a
    ratio_vol_b = vol_b / media_vol_b

    divergencia = (ratio_vol_a - ratio_vol_b).abs()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["ratio_vol_a"] = ratio_vol_a
    out["ratio_vol_b"] = ratio_vol_b
    out["divergencia"] = divergencia
    out["divergencia_activa"] = divergencia > umbral_div

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_div, banda_salida):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_div, banda_salida)

    zscore = ind["zscore"]
    div_activa = ind["divergencia_activa"]

    entradas_largo = (zscore < -umbral_z) & div_activa
    entradas_corto = (zscore > umbral_z) & div_activa

    dentro_banda = zscore.abs() < banda_salida
    salida_generica = dentro_banda | (~div_activa)

    valid = zscore.notna() & div_activa.notna()

    entradas_largo = entradas_largo.fillna(False) & valid
    entradas_corto = entradas_corto.fillna(False) & valid
    salidas_largo = salida_generica.fillna(True)
    salidas_corto = salida_generica.fillna(True)

    # Exclusividad: nunca largo y corto a la vez
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto