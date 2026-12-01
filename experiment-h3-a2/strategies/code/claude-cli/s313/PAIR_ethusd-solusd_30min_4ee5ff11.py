import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_n_corto": (3, 20, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "disloc_mult": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, z_n, z_n_corto, z_entrada, z_salida, disloc_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    media = r.rolling(window=z_n, min_periods=z_n).mean()
    desv = r.rolling(window=z_n, min_periods=z_n).std()

    z = (r - media) / desv

    # retornos de cada pata en la ventana corta, usados para detectar
    # dislocaciones idiosincráticas de una sola pata
    ret_a_corto = log_a - log_a.shift(z_n_corto)
    ret_b_corto = log_b - log_b.shift(z_n_corto)

    abs_ret_a = ret_a_corto.abs()
    abs_ret_b = ret_b_corto.abs()

    # z desplazado una barra: decisiones tomadas sobre datos ya cerrados
    z_prev = z.shift(1)
    abs_ret_a_prev = abs_ret_a.shift(1)
    abs_ret_b_prev = abs_ret_b.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    out["ret_a_corto"] = ret_a_corto
    out["ret_b_corto"] = ret_b_corto
    out["abs_ret_a_prev"] = abs_ret_a_prev
    out["abs_ret_b_prev"] = abs_ret_b_prev

    return out


def generate_signals(df_a, df_b, z_n, z_n_corto, z_entrada, z_salida, disloc_mult):
    ind = indicators(df_a, df_b, z_n, z_n_corto, z_entrada, z_salida, disloc_mult)

    z_prev = ind["z_prev"]
    abs_a = ind["abs_ret_a_prev"]
    abs_b = ind["abs_ret_b_prev"]

    valid = z_prev.notna() & abs_a.notna() & abs_b.notna()

    # dislocacion en la pata A (eth) que cayo mas: A barato relativo -> largo spread
    disloc_a = (abs_a >= disloc_mult * abs_b) & valid
    # dislocacion en la pata B (sol) que cayo mas: B barato relativo -> corto spread
    disloc_b = (abs_b >= disloc_mult * abs_a) & valid

    entradas_largo = (z_prev < -z_entrada) & disloc_a & valid
    entradas_corto = (z_prev > z_entrada) & disloc_b & valid

    # exclusividad estricta por si ambas condiciones de dislocacion coincidieran
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = (z_prev >= -z_salida) & valid
    salidas_corto = (z_prev <= z_salida) & valid

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto