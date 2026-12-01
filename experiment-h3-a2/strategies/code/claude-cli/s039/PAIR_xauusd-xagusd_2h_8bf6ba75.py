import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "n_mov": (2, 15, "int"),
    "k_ratio": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, n_mov, k_ratio):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ret_a = close_a.pct_change(n_mov).abs()
    ret_b = close_b.pct_change(n_mov).abs()

    dominancia_plata = ret_b > (k_ratio * ret_a)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["dominancia_plata"] = dominancia_plata

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, n_mov, k_ratio):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, n_mov, k_ratio)

    z = ind["z"]
    dominancia = ind["dominancia_plata"]

    valido = z.notna() & dominancia.notna()

    entradas_largo = valido & (z < -umbral_z) & dominancia
    entradas_corto = valido & (z > umbral_z) & dominancia

    salidas_largo = z.notna() & (z > -z_salida)
    salidas_corto = z.notna() & (z < z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    solapadas = entradas_largo & entradas_corto
    if solapadas.any():
        entradas_largo = entradas_largo & ~solapadas
        entradas_corto = entradas_corto & ~solapadas

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto