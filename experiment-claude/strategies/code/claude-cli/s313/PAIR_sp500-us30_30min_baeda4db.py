import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "disloc_n": (3, 30, "int"),
    "disloc_mult": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, disloc_n, disloc_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    media = r.rolling(window=z_n, min_periods=z_n).mean()
    desv = r.rolling(window=z_n, min_periods=z_n).std()
    z = (r - media) / desv

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    mov_a = ret_a.rolling(window=disloc_n, min_periods=disloc_n).sum().abs()
    mov_b = ret_b.rolling(window=disloc_n, min_periods=disloc_n).sum().abs()

    disloc_por_b = mov_b > (disloc_mult * mov_a)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mov_a"] = mov_a
    out["mov_b"] = mov_b
    out["disloc_por_b"] = disloc_por_b

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, disloc_n, disloc_mult):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, disloc_n, disloc_mult)

    z = ind["z"]
    disloc_por_b = ind["disloc_por_b"].fillna(False)

    validos = z.notna()

    entradas_largo = validos & (z < -z_entrada) & disloc_por_b
    entradas_corto = validos & (z > z_entrada) & disloc_por_b

    salidas_largo = validos & (z > -z_salida)
    salidas_corto = validos & (z < z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto