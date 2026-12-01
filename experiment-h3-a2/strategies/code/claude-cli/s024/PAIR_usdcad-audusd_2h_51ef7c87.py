import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_norm": (10, 80, "int"),
    "n_z": (30, 250, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.5, "float"),
}


def _spread(df_a, df_b, n_norm):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()
    norm_a = ret_a.rolling(n_norm).sum()
    norm_b = ret_b.rolling(n_norm).sum()
    spread = norm_a - norm_b
    return spread


def indicators(df_a, df_b, n_norm, n_z, umbral_z, umbral_salida, umbral_stop):
    spread = _spread(df_a, df_b, n_norm)
    media = spread.rolling(n_z).mean()
    desv = spread.rolling(n_z).std()
    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)
    return out


def generate_signals(df_a, df_b, n_norm, n_z, umbral_z, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, n_norm, n_z, umbral_z, umbral_salida, umbral_stop)
    z = ind["z"]
    z_prev = ind["z_prev"]

    z_valid = z.notna() & z_prev.notna()

    barato_ahora = z < -umbral_z
    barato_antes = z_prev < -umbral_z
    caro_ahora = z > umbral_z
    caro_antes = z_prev > umbral_z

    entradas_largo = z_valid & barato_ahora & barato_antes
    entradas_corto = z_valid & caro_ahora & caro_antes

    # Exclusividad estricta entre las cuatro señales
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = z_valid & ((z.abs() < umbral_salida) | (z < -umbral_stop))
    salidas_corto = z_valid & ((z.abs() < umbral_salida) | (z > umbral_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto