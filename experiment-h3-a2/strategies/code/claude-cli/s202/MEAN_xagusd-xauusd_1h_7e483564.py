import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "n_impulso": (2, 12, "int"),
    "k_impulso": (0.5, 2.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, n_impulso, k_impulso):
    ratio = df_a["close"] / df_b["close"]

    media = ratio.rolling(ventana).mean()
    desv = ratio.rolling(ventana).std()
    z = (ratio - media) / desv

    delta_ratio = ratio.diff()
    desv_delta = delta_ratio.rolling(ventana).std()

    impulso = ratio - ratio.shift(n_impulso)
    impulso_norm = impulso / desv_delta

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_delta"] = desv_delta
    out["impulso"] = impulso
    out["impulso_norm"] = impulso_norm

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, n_impulso, k_impulso):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, n_impulso, k_impulso)
    z = ind["z"]
    impulso_norm = ind["impulso_norm"]

    valid = z.notna() & impulso_norm.notna()

    spread_barato = (z < -z_entry) & (impulso_norm < -k_impulso) & valid
    spread_caro = (z > z_entry) & (impulso_norm > k_impulso) & valid

    entradas_largo = spread_barato & ~spread_caro
    entradas_corto = spread_caro & ~spread_barato

    salidas_largo = (z > -z_exit) & valid
    salidas_corto = (z < z_exit) & valid

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto