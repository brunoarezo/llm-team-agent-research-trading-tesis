import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "min_vol_ratio": (0.3, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, min_vol_ratio):
    # df_a = audjpy, df_b = usdjpy
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    vol_mediana = desv.rolling(window=500, min_periods=ventana).median()
    vol_activa = desv >= (min_vol_ratio * vol_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_activa"] = vol_activa

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, min_vol_ratio):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, min_vol_ratio)

    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    z_valid = z.notna()

    entradas_largo = vol_activa & z_valid & (z <= -z_entrada)
    entradas_corto = vol_activa & z_valid & (z >= z_entrada)

    # Exclusividad estricta (por seguridad, aunque los umbrales ya son disjuntos)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = z_valid & (z.abs() <= z_salida)
    salidas_corto = salidas_largo.copy()

    stop_adverso_largo = z_valid & (z <= -z_stop)
    stop_adverso_corto = z_valid & (z >= z_stop)

    salidas_largo = salidas_largo | stop_adverso_largo
    salidas_corto = salidas_corto | stop_adverso_corto

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto